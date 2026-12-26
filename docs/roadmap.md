# Roadmap

The project is built in phases, with each phase tested before the next lands.
The full living plan, design rationale, and limitations are in
[`ROADMAP.md`](https://github.com/mamuncseru/Embodied-Vision-Language-Action-Agent/blob/main/ROADMAP.md)
in the repository.

| Phase | What | Status |
| --- | --- | --- |
| 0 | Tabletop scene graph, software rasterizer, task generator, Phase 0 VLM probe on A40 | ✅ Done |
| 1 | `Percept` / `Action` schemas, `mock` + `hf` backends, `CallLedger`, JSONL trajectory logging | ✅ Done |
| 2 | `OraclePerception`, `GeometricCeilingPerception`, `CVPerception`, `VLMPerception`, `HybridPerception`, `NoisyPerception`, Hungarian `scoring.py` | ✅ Done |
| 3 | `SkillController`, `LLMPlanner`, `ScriptedPlanner`, `ReactivePlanner`, `RandomPlanner` | ✅ Done |
| 4 | Closed-loop `Runner`, observable failure detection, replanning with failure feedback, bounded grasp recovery | ✅ Done |
| 5 | Counterfactual replay attribution engine (`attribution.py`) and derived taxonomy | ✅ Done |
| 6 | 20-episode held-out `test` benchmark (`vlm+llm`, ceilings, floors, ablations) with paired bootstrap CIs | 🚧 Harness built and verified on `oracle+scripted` (20/20); GPU runs pending |
| 7 | Report builder (`report.py`: Markdown, self-contained HTML with failure gallery, JSON) | ✅ Built and tested; awaiting Phase 6 run directories |
| 8 | External validity: robosuite adapter behind the same environment interface | ⏳ Not started |

## Two Phase 0 lessons already baked into the code

**Grasp tolerance is measured, not guessed.** At the initial 20mm guess, even
perfect 2D boxes through `bbox_to_table_xy` only cleared 94.7% per grasp,
which compounds to a 65% ceiling on an 8-grasp `sort` episode. Raising
`GRASP_TOL` to **30mm** lifts the geometric ceiling to ~99% per grasp while
still failing weak detectors.

**Deterministic perception breaks naive replanning.** Re-perceiving an
unchanged scene after a missed grasp reproduces the same coordinates and
misses in the same place. `SkillController` therefore adds a bounded local
search (`GRASP_RECOVERY_OFFSETS`) that is explicitly ablated via
`--no-grasp-recovery` rather than silently folded into the headline number.

## Known limitations

- **~13mm 2D→3D floor:** a 2D bounding box does not determine an object's 3D
  centre. The `geometric_ceiling` arm keeps this pipeline floor separable from
  vision-model error.
- **Kinematic grasping, no contact physics:** deliberate so contact dynamics do
  not swamp the perception-vs-planning signal, at the cost of less direct
  transfer to real robots.
- **Axis-aligned bodies that never topple:** 6-DoF orientation estimation is
  out of scope for this benchmark.
