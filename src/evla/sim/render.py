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

    width: int = 512
    height: int = 384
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


def visible_fraction(scene: Scene, body_id: str, cfg: RenderConfig | None = None) -> float:
    """Fraction of `body_id`'s silhouette that survives occlusion.

    Computed by rendering the scene twice with flat unique colours — once with
    every body present, once with only this body — and comparing pixel counts.
    This is ground truth for "was the object actually visible", which is what
    separates a hallucination from a reasonable inference, and what makes the
    `occluded` tier verifiable rather than merely intended.
    """
    cfg = cfg or RenderConfig()
    flat = RenderConfig(
        width=cfg.width, height=cfg.height, supersample=1, fov_deg=cfg.fov_deg,
        eye=cfg.eye, target=cfg.target, shadows=False, noise_sigma=0.0,
        blur_radius=0.0, table_speckle=0.0, draw_gripper=cfg.draw_gripper,
    )
    target = scene.get(body_id)

    def _mask(sc: Scene) -> np.ndarray:
        cam = Camera(flat, scale=1)
        img = Image.new("RGB", (cam.w, cam.h), (0, 0, 0))
        d = ImageDraw.Draw(img)
        faces: list[Face] = []
        for b in sc.bodies:
            faces += _body_faces(b)
        if flat.draw_gripper:
            faces += _gripper_faces(sc)
        items = []
        for f in faces:
            centroid = f.verts.mean(axis=0)
            view = centroid - cam.eye
            if float(np.dot(f.normal, view)) >= 0:
                continue
            pts, depth = cam.project(f.verts)
            if np.any(depth <= 1e-3):
                continue
            col = (255, 0, 0) if f.owner == body_id else (0, 255, 0)
            items.append((float(np.linalg.norm(view)), pts, col))
        items.sort(key=lambda t: -t[0])
        for _, pts, col in items:
            d.polygon([tuple(p) for p in pts], fill=col)
        return (np.asarray(img)[:, :, 0] > 128) & (np.asarray(img)[:, :, 1] < 128)

    with_all = _mask(scene)
    alone = Scene(bodies=[target], gripper=scene.gripper, seed=scene.seed)
    solo = _mask(alone)
    total = int(solo.sum())
    if total == 0:
        return 0.0
    return float(with_all.sum()) / float(total)
