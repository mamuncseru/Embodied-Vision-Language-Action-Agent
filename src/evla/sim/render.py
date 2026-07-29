"""A small software rasterizer that turns a `Scene` into a camera frame.

No OpenGL, no EGL, no Unity — just numpy and PIL. That is a deliberate choice
(see ROADMAP.md "Why a custom simulator"): it renders identically on every
node of a headless cluster, which is what makes episodes exactly reproducible,
and it costs nothing to install.

The pipeline is the classical one:

    world geometry -> convex faces -> backface cull -> perspective project
    -> painter's-algorithm depth sort -> filled polygons -> supersample down
    -> sensor noise

Occlusion therefore falls out of the geometry rather than being faked. When a
tall cylinder hides the block behind it, the block is *actually absent from the
image*, and a vision model that reports it anyway has hallucinated something
real. That property is what the whole attribution experiment rests on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from evla.sim.scene import TABLE_COLOR, TABLE_HALF_X, TABLE_HALF_Y, Body, Scene

# Light direction: travelling from upper-front-left down onto the table.
LIGHT_DIR = np.array([0.38, 0.30, -0.87])
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)
AMBIENT = 0.52
DIFFUSE = 0.58

CYL_SEGMENTS = 20


@dataclass
class RenderConfig:
    """Camera and sensor settings.

    Everything that makes a scene *harder to see* lives here rather than in the
    scene graph, so perceptual difficulty can be swept while holding the
    planning problem fixed.
    """

    # Multiples of 28, which is the patch grid Qwen-VL's preprocessor snaps to.
    # Feeding it a size it would resize means the boxes it returns are in the
    # *resized* frame, and silently-rescaled coordinates are a nasty class of
    # bug — they look plausible and are wrong by a few percent. Rendering at a
    # native size removes the ambiguity for free.
    #
    # 1008 x 784 rather than half that, because resolution turned out to be the
    # single biggest factor in how well the VLM localises. At 504 x 392 objects
    # are only ~40px across and Qwen2.5-VL's boxes average 0.54 IoU, giving 43mm
    # of position error. At 1008 x 784 the same model on the same scenes reaches
    # 17mm — close to the 13mm geometric ceiling — for 8% more inference time.
    # See ROADMAP.md, "What the probe actually found".
    width: int = 1008
    height: int = 784
    supersample: int = 2
    fov_deg: float = 52.0
    eye: tuple[float, float, float] = (0.0, -0.58, 0.44)
    target: tuple[float, float, float] = (0.0, 0.01, 0.035)
    shadows: bool = True
    noise_sigma: float = 0.0  # in 0-255 units, applied post-downsample
    blur_radius: float = 0.0
    table_speckle: float = 3.0
    draw_gripper: bool = True

    @classmethod
    def for_tier(cls, tier: str, **overrides) -> "RenderConfig":
        """Sensor settings per difficulty tier (see ROADMAP.md)."""
        base = {
            "clean": dict(shadows=False, noise_sigma=0.0, blur_radius=0.0),
            "clutter": dict(shadows=True, noise_sigma=3.5, blur_radius=0.4),
            "occluded": dict(shadows=True, noise_sigma=4.5, blur_radius=0.6),
        }
        if tier not in base:
            raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(base)}")
        return cls(**{**base[tier], **overrides})


class Camera:
    """Pinhole camera with a look-at pose."""

    def __init__(self, cfg: RenderConfig, scale: int = 1):
        self.w = cfg.width * scale
        self.h = cfg.height * scale
        eye = np.asarray(cfg.eye, dtype=float)
        target = np.asarray(cfg.target, dtype=float)

        fwd = target - eye
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)

        self.eye = eye
        self.basis = np.stack([right, up, fwd])  # rows: camera axes in world
        self.f = (self.w / 2.0) / np.tan(np.radians(cfg.fov_deg) / 2.0)
        self.cx, self.cy = self.w / 2.0, self.h / 2.0

    def to_camera(self, pts: np.ndarray) -> np.ndarray:
        """World -> camera frame. Returns (N, 3) as (right, up, depth)."""
        return (np.atleast_2d(pts) - self.eye) @ self.basis.T

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World -> pixel coords. Returns ((N, 2) pixels, (N,) depths)."""
        cam = self.to_camera(pts)
        depth = np.maximum(cam[:, 2], 1e-4)
        px = self.cx + self.f * cam[:, 0] / depth
        py = self.cy - self.f * cam[:, 1] / depth
        return np.stack([px, py], axis=1), cam[:, 2]

    def unproject(self, pixels: np.ndarray, z_plane: float = 0.0) -> np.ndarray:
        """Pixel -> the world point where that ray meets the plane `z = z_plane`.

        This is how a 2D detection becomes a 3D target the controller can drive
        to, and it is the standard trick for a calibrated fixed camera viewing a
        known support surface: one ray plus one plane gives a unique point.

        It is exact only for points that really are on that plane. A detector
        that reports the *centre* of an object's silhouette rather than where it
        meets the table will be un-projected too far away — a systematic bias
        that shows up as position error, which is precisely what the perception
        scorer is there to quantify.
        """
        pix = np.atleast_2d(np.asarray(pixels, dtype=float))
        dirs_cam = np.stack(
            [(pix[:, 0] - self.cx) / self.f, -(pix[:, 1] - self.cy) / self.f,
             np.ones(len(pix))],
            axis=1,
        )
        dirs_world = dirs_cam @ self.basis  # rows of `basis` are the camera axes
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z_plane - self.eye[2]) / dirs_world[:, 2]
        t = np.where(np.isfinite(t) & (t > 0), t, np.nan)
        return self.eye + t[:, None] * dirs_world

    def height_at(self, xy: np.ndarray, pixel_row: float) -> float:
        """Height of the world point above `xy` that projects to `pixel_row`.

        Used to read an object's height off the top edge of its bounding box
        once its footprint is known — which the planner needs in order to
        descend to a grasp, or to stack one object on another.

        Both camera coordinates are affine in `z`, so the projection equation
        is linear and solves in closed form.
        """
        x, y = float(xy[0]), float(xy[1])
        p0 = (np.array([x, y, 0.0]) - self.eye) @ self.basis.T
        p1 = (np.array([x, y, 1.0]) - self.eye) @ self.basis.T
        a1, b1 = p0[1], p1[1] - p0[1]   # camera "up" component
        a2, b2 = p0[2], p1[2] - p0[2]   # camera depth
        k = self.cy - float(pixel_row)
        denom = self.f * b1 - k * b2
        if abs(denom) < 1e-12:
            return 0.0
        return float((k * a2 - self.f * a1) / denom)


@dataclass
class Face:
    """A convex polygon ready for painter's-algorithm compositing."""

    verts: np.ndarray  # (N, 3) world coords, counter-clockwise from outside
    rgb: tuple[int, int, int]
    normal: np.ndarray
    owner: str


def _box_faces(center: np.ndarray, dims: np.ndarray, rgb, owner: str) -> list[Face]:
    """Six faces of an axis-aligned box, wound counter-clockwise from outside."""
    hx, hy, hz = np.asarray(dims, dtype=float) / 2.0
    cx, cy, cz = np.asarray(center, dtype=float)
    # Corners indexed by (x_sign, y_sign, z_sign).
    c = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                c[(sx, sy, sz)] = np.array([cx + sx * hx, cy + sy * hy, cz + sz * hz])

    spec = [
        ([(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)], (1, 0, 0)),
        ([(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)], (-1, 0, 0)),
        ([(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)], (0, 1, 0)),
        ([(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)], (0, -1, 0)),
        ([(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], (0, 0, 1)),
        ([(-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)], (0, 0, -1)),
    ]
    return [
        Face(np.stack([c[k] for k in keys]), rgb, np.array(n, dtype=float), owner)
        for keys, n in spec
    ]


def _cylinder_faces(body: Body) -> list[Face]:
    r = body.dims[0] / 2.0
    z0, z1 = body.pos[2], body.top_z
    cx, cy = body.pos[0], body.pos[1]
    ang = np.linspace(0.0, 2.0 * np.pi, CYL_SEGMENTS, endpoint=False)
    ring = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)

    faces: list[Face] = []
    for i in range(CYL_SEGMENTS):
        j = (i + 1) % CYL_SEGMENTS
        quad = np.array(
            [
                [ring[i, 0], ring[i, 1], z0],
                [ring[j, 0], ring[j, 1], z0],
                [ring[j, 0], ring[j, 1], z1],
                [ring[i, 0], ring[i, 1], z1],
            ]
        )
        mid = (ang[i] + ang[(i + 1) % CYL_SEGMENTS]) / 2.0
        if i == CYL_SEGMENTS - 1:
            mid = (ang[i] + 2 * np.pi) / 2.0
        normal = np.array([np.cos(mid), np.sin(mid), 0.0])
        faces.append(Face(quad, body.rgb, normal, body.id))

    top = np.column_stack([ring, np.full(CYL_SEGMENTS, z1)])
    faces.append(Face(top, body.rgb, np.array([0.0, 0.0, 1.0]), body.id))
    return faces


def _tray_faces(body: Body) -> list[Face]:
    """An open box: a floor plus four wall slabs, so the interior is visible."""
    wall_t = 0.008
    hx, hy = body.dims[0] / 2.0, body.dims[1] / 2.0
    h = body.dims[2]
    x, y, z = body.pos
    faces: list[Face] = []

    floor_c = np.array([x, y, z - 0.002])
    faces += _box_faces(floor_c, np.array([2 * hx, 2 * hy, 0.004]), body.rgb, body.id)

    for sx, sy, dx, dy in (
        (1, 0, wall_t, 2 * hy),
        (-1, 0, wall_t, 2 * hy),
        (0, 1, 2 * hx, wall_t),
        (0, -1, 2 * hx, wall_t),
    ):
        c = np.array([x + sx * (hx - wall_t / 2), y + sy * (hy - wall_t / 2), z + h / 2])
        faces += _box_faces(c, np.array([dx, dy, h]), body.rgb, body.id)
    return faces


def _body_faces(body: Body) -> list[Face]:
    if body.kind == "cylinder":
        return _cylinder_faces(body)
    if body.kind == "tray":
        return _tray_faces(body)
    return _box_faces(body.center, body.dims, body.rgb, body.id)


def _gripper_faces(scene: Scene) -> list[Face]:
    """A two-finger claw on a stem. Metallic grey, so it is never mistaken for
    a task object by a colour-based detector."""
    g = scene.gripper
    x, y, z = g.pos
    metal = (98, 100, 108)
    gap = 0.016 if not g.closed else 0.008
    faces: list[Face] = []
    faces += _box_faces(np.array([x, y, z + 0.055]), np.array([0.018, 0.018, 0.07]), (78, 80, 88), "gripper")
    faces += _box_faces(np.array([x, y, z + 0.022]), np.array([0.052, 0.016, 0.012]), metal, "gripper")
    for s in (-1, 1):
        faces += _box_faces(
            np.array([x + s * gap, y, z + 0.004]), np.array([0.008, 0.014, 0.036]), metal, "gripper"
        )
    return faces


def _shade(rgb: tuple[int, int, int], normal: np.ndarray) -> tuple[int, int, int]:
    n = normal / (np.linalg.norm(normal) + 1e-9)
    lam = max(0.0, float(np.dot(n, -LIGHT_DIR)))
    k = AMBIENT + DIFFUSE * lam
    return tuple(int(np.clip(c * k, 0, 255)) for c in rgb)


def _shadow_polys(body: Body) -> list[np.ndarray]:
    """Project the body's silhouette onto the table plane along the light."""
    if body.kind == "tray":
        return []
    z = body.top_z
    if body.kind == "cylinder":
        r = body.dims[0] / 2.0
        ang = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        top = np.stack(
            [body.pos[0] + r * np.cos(ang), body.pos[1] + r * np.sin(ang), np.full(14, z)], axis=1
        )
    else:
        hx, hy = body.dims[0] / 2.0, body.dims[1] / 2.0
        top = np.array(
            [
                [body.pos[0] - hx, body.pos[1] - hy, z],
                [body.pos[0] + hx, body.pos[1] - hy, z],
                [body.pos[0] + hx, body.pos[1] + hy, z],
                [body.pos[0] - hx, body.pos[1] + hy, z],
            ]
        )
    t = -top[:, 2] / LIGHT_DIR[2]
    ground = top + t[:, None] * LIGHT_DIR
    ground[:, 2] = 0.001
    return [ground]


def render(scene: Scene, cfg: RenderConfig | None = None, rng: np.random.Generator | None = None) -> Image.Image:
    """Render `scene` to an RGB image."""
    cfg = cfg or RenderConfig()
    rng = rng or np.random.default_rng(scene.seed)
    s = max(1, cfg.supersample)
    cam = Camera(cfg, scale=s)

    img = Image.new("RGB", (cam.w, cam.h), (58, 62, 70))
    draw = ImageDraw.Draw(img, "RGBA")

    # --- table ---------------------------------------------------------
    corners = np.array(
        [
            [-TABLE_HALF_X, -TABLE_HALF_Y, 0.0],
            [TABLE_HALF_X, -TABLE_HALF_Y, 0.0],
            [TABLE_HALF_X, TABLE_HALF_Y, 0.0],
            [-TABLE_HALF_X, TABLE_HALF_Y, 0.0],
        ]
    )
    px, _ = cam.project(corners)
    draw.polygon([tuple(p) for p in px], fill=_shade(TABLE_COLOR, np.array([0.0, 0.0, 1.0])))

    if cfg.table_speckle > 0:
        # Fixed-seed speckle so the table has texture for the model to key on
        # without being a source of run-to-run variance.
        spk = np.random.default_rng(1234)
        pts = spk.uniform(
            [-TABLE_HALF_X, -TABLE_HALF_Y], [TABLE_HALF_X, TABLE_HALF_Y], size=(900, 2)
        )
        pp, _ = cam.project(np.column_stack([pts, np.zeros(len(pts))]))
        shades = spk.normal(0, cfg.table_speckle, size=len(pts))
        base = _shade(TABLE_COLOR, np.array([0.0, 0.0, 1.0]))
        for (ux, uy), sh in zip(pp, shades):
            col = tuple(int(np.clip(c + sh, 0, 255)) for c in base)
            draw.ellipse([ux - 1.2 * s, uy - 1.2 * s, ux + 1.2 * s, uy + 1.2 * s], fill=col)

    # --- shadows (before objects, after table) --------------------------
    if cfg.shadows:
        for body in scene.bodies:
            for poly in _shadow_polys(body):
                pp, _ = cam.project(poly)
                draw.polygon([tuple(p) for p in pp], fill=(0, 0, 0, 62))

    # --- objects --------------------------------------------------------
    faces: list[Face] = []
    for body in scene.bodies:
        faces += _body_faces(body)
    if cfg.draw_gripper:
        faces += _gripper_faces(scene)

    renderable = []
    for f in faces:
        centroid = f.verts.mean(axis=0)
        view = centroid - cam.eye
        if float(np.dot(f.normal, view)) >= 0:  # backface
            continue
        pts, depth = cam.project(f.verts)
        if np.any(depth <= 1e-3):
            continue
        renderable.append((float(np.linalg.norm(view)), pts, _shade(f.rgb, f.normal)))

    # Painter's algorithm: far to near. Objects are kept spaced apart by the
    # generator's clearance constraint, so centroid ordering is sound here.
    renderable.sort(key=lambda t: -t[0])
    for _, pts, col in renderable:
        draw.polygon([tuple(p) for p in pts], fill=col, outline=tuple(int(c * 0.72) for c in col))

    # --- sensor ---------------------------------------------------------
    if s > 1:
        img = img.resize((cfg.width, cfg.height), Image.LANCZOS)
    if cfg.blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(cfg.blur_radius))
    if cfg.noise_sigma > 0:
        arr = np.asarray(img, dtype=np.float32)
        arr += rng.normal(0.0, cfg.noise_sigma, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img


def _flat_cfg(cfg: RenderConfig) -> RenderConfig:
    """A copy of `cfg` with every appearance effect off, for exact masks."""
    return RenderConfig(
        width=cfg.width, height=cfg.height, supersample=1, fov_deg=cfg.fov_deg,
        eye=cfg.eye, target=cfg.target, shadows=False, noise_sigma=0.0,
        blur_radius=0.0, table_speckle=0.0, draw_gripper=cfg.draw_gripper,
    )


def render_id_mask(scene: Scene, cfg: RenderConfig | None = None) -> tuple[np.ndarray, list[str]]:
    """Render body indices instead of colours.

    Each body is filled with a flat unique colour and no anti-aliasing, so the
    result is an exact per-pixel ownership map. Everything the project needs to
    know about *what was actually visible* — occlusion fractions, ground-truth
    bounding boxes — is read off this one pass.
    """
    cfg = _flat_cfg(cfg or RenderConfig())
    cam = Camera(cfg, scale=1)
    ids = [b.id for b in scene.bodies]
    index = {bid: i for i, bid in enumerate(ids)}

    img = Image.new("RGB", (cam.w, cam.h), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    faces: list[Face] = []
    for b in scene.bodies:
        faces += _body_faces(b)
    if cfg.draw_gripper:
        faces += _gripper_faces(scene)

    items = []
    for f in faces:
        centroid = f.verts.mean(axis=0)
        view = centroid - cam.eye
        if float(np.dot(f.normal, view)) >= 0:
            continue
        pts, depth = cam.project(f.verts)
        if np.any(depth <= 1e-3):
            continue
        # +1 so background stays 0; the gripper gets its own high index.
        code = index.get(f.owner, len(ids)) + 1
        items.append((float(np.linalg.norm(view)), pts, (code % 256, code // 256, 0)))

    items.sort(key=lambda t: -t[0])
    for _, pts, col in items:
        draw.polygon([tuple(p) for p in pts], fill=col)

    arr = np.asarray(img).astype(np.int32)
    mask = arr[:, :, 0] + 256 * arr[:, :, 1] - 1
    return mask, ids


def _solo_area(scene: Scene, body_id: str, cfg: RenderConfig) -> int:
    """Silhouette area the body would have with nothing else in the scene."""
    solo = Scene(bodies=[scene.get(body_id)], gripper=scene.gripper, seed=scene.seed)
    solo_mask, _ = render_id_mask(solo, RenderConfig(**{**vars(cfg), "draw_gripper": False}))
    return int((solo_mask == 0).sum())


def visible_fractions(scene: Scene, cfg: RenderConfig | None = None) -> dict[str, float]:
    """Visible fraction for every body, from one shared full-scene render.

    The per-body entry point re-renders the whole scene each time it is asked,
    so computing this for ten bodies did twenty renders where eleven suffice.
    Since `ground_truth_boxes` needs all of them at once, and it runs on every
    perception score, that redundancy was worth removing.
    """
    cfg = cfg or RenderConfig()
    mask, ids = render_id_mask(scene, cfg)
    out: dict[str, float] = {}
    for i, bid in enumerate(ids):
        total = _solo_area(scene, bid, cfg)
        out[bid] = float((mask == i).sum()) / float(total) if total else 0.0
    return out


def visible_fraction(scene: Scene, body_id: str, cfg: RenderConfig | None = None) -> float:
    """Fraction of `body_id`'s silhouette that survives occlusion.

    This is ground truth for "was the object actually visible", which is what
    separates a hallucination from a reasonable inference, and what makes the
    `occluded` tier verifiable rather than merely intended.
    """
    cfg = cfg or RenderConfig()
    mask, ids = render_id_mask(scene, cfg)
    i = ids.index(body_id)
    total = _solo_area(scene, body_id, cfg)
    return float((mask == i).sum()) / float(total) if total else 0.0


def bbox_to_table_xy(bbox: tuple[float, float, float, float], cam: Camera,
                     z_plane: float = 0.0) -> np.ndarray:
    """Convert an image bounding box to the object's centre on the table.

    The naive reading — un-project the bottom-centre of the box — lands on the
    object's *near* edge, not its centre, because that is the part of the
    silhouette closest to the camera. On this camera the resulting bias runs
    2-7cm, which is larger than the 2cm grasp tolerance: a flawless detector
    would still miss every grasp. So the bias has to be removed, and it can be,
    using only observable quantities.

    Given the un-projected near-edge point, its camera depth converts the box's
    pixel width into a metric width; half of that is how far the centre sits
    behind the near edge, along the camera's line of sight. Push the point back
    by that amount.

    Nothing here reads the scene graph — box, camera calibration, and the
    flat-table assumption are all a real system would have.
    """
    x0, y0, x1, y1 = bbox
    near = cam.unproject(np.array([[(x0 + x1) / 2.0, y1]]), z_plane)[0]
    if not np.all(np.isfinite(near)):
        return np.array([np.nan, np.nan])

    depth = float(cam.to_camera(near[None])[0, 2])
    half_width = 0.5 * (x1 - x0) * depth / cam.f

    away = near[:2] - np.asarray(cam.eye)[:2]
    n = float(np.linalg.norm(away))
    if n < 1e-9:
        return near[:2]
    return near[:2] + half_width * (away / n)


@dataclass
class GroundTruthBox:
    """Where a body actually appears in the frame, and how much of it shows."""

    body_id: str
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels
    visible_fraction: float
    n_pixels: int

    @property
    def bottom_center(self) -> tuple[float, float]:
        """The point that un-projects to the body's footprint on the table."""
        x0, _, x1, y1 = self.bbox
        return ((x0 + x1) / 2.0, float(y1))


def ground_truth_boxes(scene: Scene, cfg: RenderConfig | None = None,
                       min_visible: float = 0.10) -> dict[str, GroundTruthBox]:
    """Visible bodies with their exact image boxes.

    Bodies below `min_visible` are omitted: a detector cannot fairly be marked
    down for missing something the camera cannot see, and a detector that
    reports one anyway is guessing from prior rather than looking, which the
    scorer counts as a false positive.
    """
    cfg = cfg or RenderConfig()
    mask, ids = render_id_mask(scene, cfg)
    out: dict[str, GroundTruthBox] = {}
    for i, bid in enumerate(ids):
        ys, xs = np.nonzero(mask == i)
        if len(xs) == 0:
            continue
        total = _solo_area(scene, bid, cfg)
        vf = float(len(xs)) / float(total) if total else 0.0
        if vf < min_visible:
            continue
        out[bid] = GroundTruthBox(
            body_id=bid,
            bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
            visible_fraction=vf,
            n_pixels=int(len(xs)),
        )
    return out
