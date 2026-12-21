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
        apc_alpha: float = 0.05,
    ):
        if project_eve_dir not in sys.path:
            sys.path.insert(0, project_eve_dir)
        from tokenizers import Tokenizer
        from eve_slm.model import load_eve_checkpoint

        self.ckpt_path = ckpt_path
        self.device = device
        self.loopcd_w = float(loopcd_w)
        self.apc_alpha = float(apc_alpha)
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
            "apc_alpha": self.apc_alpha,
        }

    def swap_lora(self, lora_path: str | None) -> float:
        t0 = time.perf_counter()
        self.active_lora = lora_path
        return (time.perf_counter() - t0) * 1000.0

    def _decode_keep_protocol(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False).replace("<|im_end|>", "").replace("<|eos|>", "").strip()

    def _generate_step_with_entropy(self, ids: list[int], max_tokens: int, temperature: float, stop_ids: set[int]) -> tuple[list[int], dict[str, float]]:
        """Stateful O(1) decode with H(p_3) entropy tracking and verified Wave 1+2 LoopCD-Logit + APC mask."""
        import torch
        import torch.nn.functional as F

        cur_in = torch.tensor([ids[-int(self.cfg.max_seq_len):]], dtype=torch.long, device=self.device)
        cache = None
        gen: list[int] = []
        entropies: list[float] = []
        width_mult = self.cfg.hidden_size / self.cfg.base_width
        use_loopcd = (
            self.loopcd_w > 0.0
            and hasattr(self.model, "prelude")
            and hasattr(self.model, "core")
            and hasattr(self.model, "polish")
        )

        with torch.no_grad():
            for _ in range(max_tokens):
                if use_loopcd:
                    next_cache = {}
                    x = self.model.embed(cur_in)
                    x, c_pre = self.model.prelude(x, slot_cache=(cache.get("prelude") if cache else None), use_cache=True)
                    next_cache["prelude"] = c_pre
                    h_loop1, h_loop3 = None, None
                    n_loops = int(getattr(self.cfg, "num_loops", 3))
                    for r in range(n_loops):
                        for b_idx, blk in enumerate(self.model.core):
                            skey = f"loop{r}_blk{b_idx}"
                            x, c_blk = blk(x, slot_cache=(cache.get(skey) if cache else None), use_cache=True)
                            next_cache[skey] = c_blk
                        if r == 0:
                            h_loop1 = x[:, -1, :].clone()
                        elif r == n_loops - 1:
                            h_loop3 = x[:, -1, :].clone()
                    x_pol, c_pol = self.model.polish(x, slot_cache=(cache.get("polish") if cache else None), use_cache=True)
                    next_cache["polish"] = c_pol
                    cache = next_cache

                    emb_w = self.model.embed.weight
                    z1_fast = (F.linear(self.model.final_norm(h_loop1), emb_w) / width_mult)[0].float()
                    z3_fast = (F.linear(self.model.final_norm(h_loop3), emb_w) / width_mult)[0].float()
                    z3 = (F.linear(self.model.final_norm(x_pol[:, -1, :]), emb_w) / width_mult)[0].float()

                    # Exact verified Wave 1 + Wave 2 formula: LoopCD-Logit (w=0.6) + APC mask (alpha=0.05)
                    p3 = F.softmax(z3, dim=-1).clamp_min(1e-10)
                    h_ent = float(-(p3 * torch.log(p3)).sum().item())
                    top2 = torch.topk(p3, 2).values
                    margin = float((top2[0] - top2[1]).item())
                    w_eff = self.loopcd_w * (1.0 - margin)
                    logits = z3 + w_eff * (z3_fast - z1_fast)
                    if self.apc_alpha > 0.0:
                        logits = logits.masked_fill(p3 < (self.apc_alpha * float(top2[0].item())), -1e9)
                else:
                    out = self.model(cur_in, past_cache=cache, use_cache=True)
                    cache = out.get("cache")
                    logits = out["logits"][0, -1].float()
                    p3 = F.softmax(logits, dim=-1).clamp_min(1e-10)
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
                cur_in = torch.tensor([[nxt]], dtype=torch.long, device=self.device)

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
        eos = self.tok.token_to_id("<|eos|>")
        im_end = self.tok.token_to_id("<|im_end|>")
        stop_ids = {s for s in (eos, im_end) if s is not None} or {2}
        ids = self.tok.encode(prompt).ids
        if n_samples == 1 and self.loopcd_w > 0.0:
            gen, metrics = self._generate_step_with_entropy(ids, max_tokens, temperature, stop_ids)
            self.last_metrics = metrics
            return [self._decode_keep_protocol(gen)]
        seqs = self.model.generate_batch(
            ids,
            num_samples=n_samples,
            max_new_tokens=max_tokens,
            temperature=temperature,
            stop_ids=stop_ids,
        )
        self.last_metrics = {"mean_entropy": 0.0, "max_entropy": 0.0}
        return [self._decode_keep_protocol(s) for s in seqs]

    def generate_with_metrics(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
        n_samples: int = 1,
    ) -> tuple[list[str], dict[str, float]]:
        eos = self.tok.token_to_id("<|eos|>")
        im_end = self.tok.token_to_id("<|im_end|>")
        stop_ids = {s for s in (eos, im_end) if s is not None} or {2}
        ids = self.tok.encode(prompt).ids
        if n_samples == 1:
            gen, metrics = self._generate_step_with_entropy(ids, max_tokens, temperature, stop_ids)
            self.last_metrics = metrics
            return [self._decode_keep_protocol(gen)], dict(metrics)
        out = self.generate(prompt, max_tokens=max_tokens, temperature=temperature, seed=seed, n_samples=n_samples)
        return out, dict(self.last_metrics)
