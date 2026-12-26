# Running on a GPU cluster

The repository includes two Slurm wrappers (`bench/probe.sh` and
`bench/bench.sh`) written for a site-specific Slurm cluster with offline GPU
nodes (`partition=gpu`, `gres=gpu:a40:1`). Adjust the `#SBATCH` directives
(`--partition`, `--nodelist`, `--gres`) for your own cluster.

## Offline GPU nodes

On clusters where compute nodes have no outbound internet route:

1. Download the Hugging Face weights from the login node first (see
   [Running the real models](real-models.md#pre-downloading-weights)).
2. Export offline flags in the batch script so `transformers` does not spend
   ~60s per call in DNS retries:

```bash
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

Both `bench/probe.sh` and `bench/bench.sh` set these automatically, and
`HFBackend` resolves cached repo IDs to local snapshot directories via
`resolve_model_path()`.

## Submitting jobs

### Phase 0 perception probe

```bash
sbatch bench/probe.sh --arms vlm --model Qwen/Qwen2.5-VL-7B-Instruct \
  --out bench/probe_vlm7b_x2.json
```

Logs go to `bench/probe_<jobid>.log` (ignored by `.gitignore`).

### Benchmark arms

`bench/bench.sh` forwards all arguments directly to `python3 -u -m evla.cli`:

```bash
sbatch bench/bench.sh --backend hf run --arm vlm+llm --split test \
  --attribute --out runs/vlm_llm_test

sbatch bench/bench.sh --backend hf run --arm oracle+llm --split test \
  --out runs/oracle_llm_test

sbatch bench/bench.sh --backend hf run --arm vlm+scripted --split test \
  --out runs/vlm_scripted_test
```

Logs go to `bench/bench_<jobid>.log`. Once all run directories are written,
build the combined report on CPU from the login node:

```bash
PYTHONPATH=src python3 -m evla.cli report --runs runs --out runs/report
```
