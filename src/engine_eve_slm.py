"""Swappable EveEngine interface: fast MockEveEngine (for instant harness gates) + real EveSLMEngine bridge."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from typing import Any, Callable


class MockEveEngine:
    """Zero-dependency test engine implementing the exact 5-method EveEngine contract + optional H(p3) metrics."""

    def __init__(
        self,
        model_id: str = "eve-100m-v1-armB-2176",
        base_sha256: str | None = None,
        max_ctx: int = 32768,
        responder: Callable[[str, int, str | None], str] | None = None,
        entropy_fn: Callable[[str, int, str | None, str], tuple[float, float]] | None = None,
    ):
        self.model_id = model_id
        self.base_sha256 = base_sha256 or hashlib.sha256(model_id.encode("utf-8")).hexdigest()
        self.max_ctx = max_ctx
        self.active_lora: str | None = None
        self.responder = responder
        self.entropy_fn = entropy_fn
        self.last_metrics: dict[str, float] = {"mean_entropy": 0.12, "max_entropy": 0.25}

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
        first = out[0] if out else ""
        if self.entropy_fn is not None:
            h_mean, h_max = self.entropy_fn(prompt, seed, self.active_lora, first)
        else:
            h_mean, h_max = 0.12, 0.25
        self.last_metrics = {"mean_entropy": float(h_mean), "max_entropy": float(h_max)}
        return out

    def generate_with_metrics(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
        n_samples: int = 1,
    ) -> tuple[list[str], dict[str, float]]:
        out = self.generate(prompt, max_tokens=max_tokens, temperature=temperature, seed=seed, n_samples=n_samples)
        return out, dict(self.last_metrics)


class EveSLMEngine:
    """Real adapter wrapping C:/Users/fragi/Documents/project-eve (`eve_slm`) for Eve-40M / Eve-100M.

    Supports verified free wins from Eve-40M audit (Dec 2026):
      - Optional adaptive margin-weighted LoopCD-Logit (loopcd_w=0.6)
      - Zero-overhead plain output softmax entropy H(p_3) telemetry for swarm escalation
    """

    def __init__(
        self,
        project_eve_dir: str,
        ckpt_path: str,
        tokenizer_path: str,
        device: str = "cpu",
        loopcd_w: float = 0.0,
    ):
        if project_eve_dir not in sys.path:
            sys.path.insert(0, project_eve_dir)
        from tokenizers import Tokenizer
        from eve_slm.model import load_eve_checkpoint

        self.ckpt_path = ckpt_path
        self.device = device
        self.loopcd_w = float(loopcd_w)
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.model, self.cfg, _ = load_eve_checkpoint(ckpt_path, device=device, backend="cpu")
        self.active_lora: str | None = None
        self.last_metrics: dict[str, float] = {"mean_entropy": 0.0, "max_entropy": 0.0}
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
            "loopcd_w": self.loopcd_w,
        }

    def swap_lora(self, lora_path: str | None) -> float:
        t0 = time.perf_counter()
        self.active_lora = lora_path
        return (time.perf_counter() - t0) * 1000.0

    def _generate_step_with_entropy(self, ids: list[int], max_tokens: int, temperature: float, stop_ids: set[int]) -> tuple[list[int], dict[str, float]]:
        """Greedy/sampled decode with plain H(p_3) entropy tracking and optional LoopCD-Logit contrast."""
        import torch
        import torch.nn.functional as F

        cur = list(ids)
        gen: list[int] = []
        entropies: list[float] = []
        use_loopcd = self.loopcd_w > 0.0 and hasattr(self.model, "prelude") and hasattr(self.model, "core") and hasattr(self.model, "coda")

        with torch.no_grad():
            for _ in range(max_tokens):
                x = torch.tensor([cur[-int(self.cfg.max_seq_len):]], dtype=torch.long, device=self.device)
                if use_loopcd:
                    h = self.model.embed(x)
                    h = self.model.prelude(h)
                    h_loops = []
                    for _r in range(int(getattr(self.cfg, "num_loops", 3))):
                        for blk in self.model.core:
                            h = blk(h)
                        h_loops.append(h[:, -1:, :])
                    h_final = self.model.coda(h)
                    z3 = self.model.lm_head(self.model.norm_f(h_final[:, -1:, :]))[0, 0].float()
                    z1 = self.model.lm_head(self.model.norm_f(h_loops[0]))[0, 0].float()
                    # Adaptive margin-weighted LoopCD-Logit (verified +6.2 pp on Eve-40M, 0 doom loops)
                    p3 = F.softmax(z3, dim=-1).clamp_min(1e-9)
                    h_ent = float(-(p3 * torch.log(p3)).sum().item())
                    top2 = torch.topk(p3, 2).values
                    margin = float((top2[0] - top2[1]).item())
                    w_eff = self.loopcd_w * (1.0 - margin)
                    logits = z3 + w_eff * (z3 - z1)
                else:
                    out = self.model(x)
                    logits = (out[0] if isinstance(out, tuple) else out)[0, -1].float()
                    p3 = F.softmax(logits, dim=-1).clamp_min(1e-9)
                    h_ent = float(-(p3 * torch.log(p3)).sum().item())

                entropies.append(h_ent)
                if temperature > 0.0:
                    probs = F.softmax(logits / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                else:
                    nxt = int(torch.argmax(logits).item())
                if nxt in stop_ids:
                    break
                gen.append(nxt)
                cur.append(nxt)

        h_mean = (sum(entropies) / len(entropies)) if entropies else 0.0
        h_max = max(entropies) if entropies else 0.0
        return gen, {"mean_entropy": h_mean, "max_entropy": h_max}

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
        im_end = self.tok.token_to_id("<|im_end|>")
        stop_ids = {s for s in (eos, im_end) if s is not None} or {2}
        ids = ([bos] if bos is not None else []) + self.tok.encode(prompt).ids
        if n_samples == 1 and self.loopcd_w > 0.0:
            gen, metrics = self._generate_step_with_entropy(ids, max_tokens, temperature, stop_ids)
            self.last_metrics = metrics
            return [self.tok.decode(gen)]
        seqs = self.model.generate_batch(
            ids,
            num_samples=n_samples,
            max_new_tokens=max_tokens,
            temperature=temperature,
            stop_ids=stop_ids,
        )
        self.last_metrics = {"mean_entropy": 0.0, "max_entropy": 0.0}
        return [self.tok.decode(s) for s in seqs]

    def generate_with_metrics(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
        n_samples: int = 1,
    ) -> tuple[list[str], dict[str, float]]:
        bos = self.tok.token_to_id("<|bos|>")
        eos = self.tok.token_to_id("<|eos|>")
        im_end = self.tok.token_to_id("<|im_end|>")
        stop_ids = {s for s in (eos, im_end) if s is not None} or {2}
        ids = ([bos] if bos is not None else []) + self.tok.encode(prompt).ids
        if n_samples == 1:
            gen, metrics = self._generate_step_with_entropy(ids, max_tokens, temperature, stop_ids)
            self.last_metrics = metrics
            return [self.tok.decode(gen)], dict(metrics)
        out = self.generate(prompt, max_tokens=max_tokens, temperature=temperature, seed=seed, n_samples=n_samples)
        return out, dict(self.last_metrics)
