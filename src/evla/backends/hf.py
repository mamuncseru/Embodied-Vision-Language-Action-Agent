"""Local HuggingFace backend: a vision-language model and a text model.

Both are optional and loaded lazily, so a run that only needs the planner never
pays for the VLM's weights, and vice versa. On an A40 a 7B VLM in bf16 leaves
plenty of room for a 7B text model alongside, which is why they are separate
handles rather than one shared model.

Generation is greedy by default. Temperature is a confound this project does
not need: a run that cannot be reproduced exactly cannot support the
counterfactual replay that the attribution engine depends on.
"""

from __future__ import annotations

import os
import time

from PIL import Image

from evla.ledger import CallLedger

DEFAULT_VLM = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_LLM = "Qwen/Qwen2.5-7B-Instruct"


def resolve_model_path(model_id: str) -> str:
    """Map a hub repo id onto its local snapshot directory when one exists.

    The gpu nodes have no route to the internet, so runs there set
    HF_HUB_OFFLINE. That alone is not enough: transformers' tokenizer loader
    calls `model_info()` unconditionally to decide whether to apply a
    Mistral-specific regex patch, and under offline mode that raises rather
    than degrading gracefully — a cached model fails to load with a network
    error. Handing `from_pretrained` a filesystem path short-circuits the
    lookup before it happens.

    Falls back to the original id if nothing is cached, so behaviour on a
    networked machine is unchanged.
    """
    if os.path.isdir(model_id):
        return model_id
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        return model_id


class HFBackend:
    def __init__(self, ledger: CallLedger | None = None,
                 vlm_model: str = DEFAULT_VLM, llm_model: str = DEFAULT_LLM,
                 device_map: str = "auto", dtype: str = "bfloat16"):
        self.ledger = ledger if ledger is not None else CallLedger()
        self.vlm_model = vlm_model
        self.llm_model = llm_model
        self.device_map = device_map
        self.dtype = dtype
        self.name = f"hf:{vlm_model.split('/')[-1]}"
        self._vlm = None
        self._vlm_proc = None
        self._llm = None
        self._llm_tok = None

    # -- loading -----------------------------------------------------------

    def _torch_dtype(self):
        import torch
        return {"bfloat16": torch.bfloat16, "float16": torch.float16,
                "float32": torch.float32}[self.dtype]

    def load_vlm(self):
        if self._vlm is not None:
            return
        import torch  # noqa: F401
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path = resolve_model_path(self.vlm_model)
        # use_fast=False is required here, not a preference. transformers 4.57's
        # fast image processor calls torch.compiler.is_compiling(), which does
        # not exist before torch 2.3, and this host has 2.2.2. The slow
        # processor takes a different code path and works. Revisit if torch is
        # upgraded -- the fast path is meaningfully quicker on large batches,
        # though at one frame per call it makes little difference.
        self._vlm_proc = AutoProcessor.from_pretrained(path, use_fast=False)
        self._vlm = AutoModelForImageTextToText.from_pretrained(
            path, dtype=self._torch_dtype(), device_map=self.device_map,
        )
        self._vlm.eval()

    def load_llm(self):
        if self._llm is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = resolve_model_path(self.llm_model)
        self._llm_tok = AutoTokenizer.from_pretrained(path)
        self._llm = AutoModelForCausalLM.from_pretrained(
            path, dtype=self._torch_dtype(), device_map=self.device_map,
        )
        self._llm.eval()

    # -- inference ---------------------------------------------------------

    def complete_vision(self, system: str, prompt: str, images: list[Image.Image],
                        purpose: str = "", max_tokens: int = 1024) -> str:
        import torch

        self.load_vlm()
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        messages = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})

        text = self._vlm_proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._vlm_proc(text=[text], images=list(images), return_tensors="pt")
        inputs = inputs.to(self._vlm.device)

        t0 = time.time()
        with torch.inference_mode():
            out = self._vlm.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        elapsed = time.time() - t0

        n_in = int(inputs["input_ids"].shape[1])
        gen = out[0][n_in:]
        reply = self._vlm_proc.decode(gen, skip_special_tokens=True)

        self.ledger.charge(purpose or "vision", self.vlm_model, n_in, int(gen.shape[0]),
                           images=len(images), seconds=elapsed)
        return reply.strip()

    def complete(self, system: str, prompt: str, purpose: str = "",
                 max_tokens: int = 512) -> str:
        import torch

        self.load_llm()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        text = self._llm_tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._llm_tok([text], return_tensors="pt").to(self._llm.device)

        t0 = time.time()
        with torch.inference_mode():
            out = self._llm.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                     pad_token_id=self._llm_tok.eos_token_id)
        elapsed = time.time() - t0

        n_in = int(inputs["input_ids"].shape[1])
        gen = out[0][n_in:]
        reply = self._llm_tok.decode(gen, skip_special_tokens=True)

        self.ledger.charge(purpose or "text", self.llm_model, n_in, int(gen.shape[0]),
                           seconds=elapsed)
        return reply.strip()
