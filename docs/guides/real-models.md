# Running the real models

By default, `evla.cli` uses `--backend mock` so tests and CPU experiments run
without GPU hardware or weights. Switching to `--backend hf` loads local
Hugging Face models through `HFBackend` (`src/evla/backends/hf.py`).

## Default models

- **Vision-language model (`--vlm-model`):** `Qwen/Qwen2.5-VL-7B-Instruct`
- **Planner LLM (`--llm-model`):** `Qwen/Qwen2.5-7B-Instruct`

Both are loaded lazily on first use in `bfloat16` with `device_map="auto"` and
**greedy decoding** (`do_sample=False`). Greedy decoding is deliberate:
counterfactual replay requires deterministic behaviour on a given seed.

A single 48GB GPU (such as an NVIDIA A40) holds both 7B models in `bfloat16`
simultaneously (~30GB combined).

## Pre-downloading weights

If your GPU machine has no outbound internet access, download the snapshots on
a networked machine first:

```bash
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct")
snapshot_download("Qwen/Qwen2.5-7B-Instruct")
'
```

`resolve_model_path()` in `src/evla/backends/hf.py` resolves each repo ID to
its local cache directory before calling `from_pretrained()`, avoiding offline
network lookups in `transformers`.

## Running the Phase 0 probe and benchmark arms

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"

# Phase 0 VLM perception probe on 30 val frames
python3 bench/probe.py --arms vlm --model Qwen/Qwen2.5-VL-7B-Instruct \
  --out bench/probe_vlm7b_x2.json

# Full VLA agent on 20 test episodes with counterfactual attribution
python3 -m evla.cli --backend hf run --arm vlm+llm --split test --attribute \
  --out runs/vlm_llm_test

# Isolate planner (perfect eyes) and perception (perfect planner)
python3 -m evla.cli --backend hf run --arm oracle+llm --split test \
  --out runs/oracle_llm_test
python3 -m evla.cli --backend hf run --arm vlm+scripted --split test \
  --out runs/vlm_scripted_test
```

## Notes on `torch` and `transformers` versions

- `HFBackend.load_vlm()` passes `use_fast=False` to `AutoProcessor.from_pretrained`
  because newer `transformers` fast image processors call
  `torch.compiler.is_compiling()`, which is absent in `torch 2.2.x`.
- Every `complete_vision()` and `complete()` call is charged to `CallLedger`
  with exact prompt/completion token counts, image count, and wall-clock
  seconds.
