"""Swappable EveEngine interface: fast MockEveEngine (for instant harness gates) + real EveSLMEngine bridge."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from typing import Any, Callable


class MockEveEngine:
    """Zero-dependency test engine implementing the exact 5-method EveEngine contract."""

    def __init__(
        self,
        model_id: str = "eve-100m-v1-armB-2176",
        base_sha256: str | None = None,
        max_ctx: int = 32768,
        responder: Callable[[str, int, str | None], str] | None = None,
    ):
        self.model_id = model_id
        self.base_sha256 = base_sha256 or hashlib.sha256(model_id.encode("utf-8")).hexdigest()
        self.max_ctx = max_ctx
        self.active_lora: str | None = None
        self.responder = responder

    def info(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "base_sha256": self.base_sha256,
            "max_ctx": self.max_ctx,
            "active_lora": self.active_lora,
        }

    def swap_lora(self, lora_path: str | None) -> float:
        t0 = time.perf_counter()
        self.active_lora = lora_path
        return (time.perf_counter() - t0) * 1000.0

    def generate(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
        n_samples: int = 1,
    ) -> list[str]:
        out = []
        for i in range(n_samples):
            if self.responder is not None:
                out.append(self.responder(prompt, seed + i, self.active_lora))
            else:
                out.append(f"ok:{prompt[:24]}:s{seed + i}")
        return out


class EveSLMEngine:
    """Real adapter wrapping C:/Users/fragi/Documents/project-eve (`eve_slm`) for Eve-40M / Eve-100M."""

    def __init__(self, project_eve_dir: str, ckpt_path: str, tokenizer_path: str, device: str = "cpu"):
        if project_eve_dir not in sys.path:
            sys.path.insert(0, project_eve_dir)
        from tokenizers import Tokenizer
        from eve_slm.model import load_eve_checkpoint

        self.ckpt_path = ckpt_path
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.model, self.cfg, _ = load_eve_checkpoint(ckpt_path, device=device, backend="cpu")
        self.active_lora: str | None = None
        with open(ckpt_path, "rb") as f:
            h = hashlib.sha256()
            while chunk := f.read(1 << 20):
                h.update(chunk)
            self.base_sha256 = h.hexdigest()

    def info(self) -> dict[str, Any]:
        return {
            "model_id": os.path.basename(self.ckpt_path),
            "base_sha256": self.base_sha256,
            "max_ctx": int(self.cfg.max_seq_len),
            "active_lora": self.active_lora,
        }

    def swap_lora(self, lora_path: str | None) -> float:
        t0 = time.perf_counter()
        self.active_lora = lora_path
        return (time.perf_counter() - t0) * 1000.0

    def generate(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
        n_samples: int = 1,
    ) -> list[str]:
        bos = self.tok.token_to_id("<|bos|>")
        eos = self.tok.token_to_id("<|eos|>")
        ids = ([bos] if bos is not None else []) + self.tok.encode(prompt).ids
        seqs = self.model.generate_batch(
            ids,
            num_samples=n_samples,
            max_new_tokens=max_tokens,
            temperature=temperature,
            stop_ids={eos} if eos is not None else {2},
        )
        return [self.tok.decode(s) for s in seqs]
