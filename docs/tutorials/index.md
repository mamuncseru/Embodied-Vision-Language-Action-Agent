# Tutorials

Four short walkthroughs following the stack from bottom to top: environment,
perception, closed-loop control, and counterfactual attribution. Every snippet
runs on a laptop CPU with no GPU and no model download.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Meet the tabletop](tabletop.md) | Deterministic episode generation, software rendering, and low-level motor actions | 10 min |
| 02 | [Perception arms and scoring](perception.md) | `OraclePerception`, `GeometricCeilingPerception`, `CVPerception`, and Hungarian scoring | 15 min |
| 03 | [Closing the loop](closed-loop.md) | Perceive–plan–act cycles, why `occluded_search` needs replanning, and grasp recovery | 15 min |
| 04 | [Attributing a failure](attribution.md) | Running the counterfactual replay ladder and comparing causal vs. correlational scores | 15 min |

All snippets assume you are at the repository root with `src/` on the path:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```
