"""Leaderless per-task coordinator, LightWM two-box memory, all 4 swarm modes, and adaptive hop driver."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from .hop_sync import BlobStore, LocalMemoryStore, build_compact_hop_offer, choose_hop_mode
from .mesh import EvePeerNode, EveWireClient
from .wire import encode_frame


def parse_claim_tuples(raw_text: str, default_source: str = "") -> list[dict[str, Any]]:
    """Parses compact typed claim tuples from a worker's JSON/JSONL output.

    Accepts:
      - Positional lists: ["entity", "attr", "val", "unit_or_date", "source_ref"]
      - Dict objects: {"entity_key"/"e", "attribute"/"a", "value"/"v", "unit_or_date"/"u", "source_ref"/"s", "stance"}
      - Wrapped {"claims": [...]} or raw JSON arrays / newline-separated JSON objects.
    """
    text = raw_text.strip()
    if not text:
        return []

    def _to_claim(item: Any) -> dict[str, Any] | None:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            return {
                "entity_key": str(item[0]),
                "attribute": str(item[1]),
                "value": str(item[2]),
                "unit_or_date": str(item[3]) if len(item) > 3 and item[3] is not None else "",
                "source_ref": str(item[4]) if len(item) > 4 and item[4] else default_source,
                "stance": str(item[5]) if len(item) > 5 and item[5] else "assert",
            }
        if isinstance(item, dict):
            ek = item.get("entity_key", item.get("entity", item.get("e", "")))
            attr = item.get("attribute", item.get("attr", item.get("a", "")))
            val = item.get("value", item.get("val", item.get("v", "")))
            if ek and attr and str(val) != "":
                return {
                    "entity_key": str(ek),
                    "attribute": str(attr),
                    "value": str(val),
                    "unit_or_date": str(item.get("unit_or_date", item.get("unit", item.get("u", "")))),
                    "source_ref": str(item.get("source_ref", item.get("source", item.get("s", ""))) or default_source),
                    "stance": str(item.get("stance", "assert") or "assert"),
                }
        return None

    parsed_items: list[Any] = []
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and isinstance(obj.get("claims"), list):
            parsed_items = obj["claims"]
        elif isinstance(obj, list):
            parsed_items = obj
        elif isinstance(obj, dict):
            parsed_items = [obj]
    except Exception:
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, list):
                    parsed_items.extend(obj)
                else:
                    parsed_items.append(obj)
            except Exception:
                continue

    out: list[dict[str, Any]] = []
    for it in parsed_items:
        c = _to_claim(it)
        if c is not None:
            out.append(c)
    return out


class LightWM:
    """Two-box working memory: pinned global goal prefix + cleared per-subtask scratchpad."""

    def __init__(self, pinned_goal: str):
        self.pinned_goal = pinned_goal
        self.prefix_bytes = pinned_goal.encode("utf-8")
        self.prefix_hash = hashlib.sha256(self.prefix_bytes).digest()[:16]
        self.scratchpad: str = ""

    def set_subtask(self, text: str):
        self.scratchpad = text

    def clear_subtask(self):
        self.scratchpad = ""


class SwarmCoordinator:
    """Leaderless coordinator running on any peer node with fast-chip handoff and 4 execution modes."""

    def __init__(self, local_node: EvePeerNode, client: EveWireClient, peer_urls: dict[str, str]):
        self.local = local_node
        self.client = client
        self.peer_urls = dict(peer_urls)  # peer_id -> base_url
        self._known_prefixes: set[tuple[str, bytes]] = set()

    def discover_health(self, timeout: float = 2.0) -> dict[str, dict[int, Any]]:
        alive = {self.local.peer_id: self.local.compact_health()}
        with ThreadPoolExecutor(max_workers=max(len(self.peer_urls), 1)) as pool:
            futs = {
                pool.submit(self.client.request, url, "GET", "/h", None, None, timeout): pid
                for pid, url in self.peer_urls.items()
                if pid != self.local.peer_id
            }
            for fut in as_completed(futs):
                pid = futs[fut]
                try:
                    code, data, _, _ = fut.result()
                    if code == 200 and isinstance(data, dict):
                        alive[pid] = data
                except Exception:
                    continue
        return alive

    def _call_worker(self, pid: str, wm: LightWM, prompt: str, lora: str | None, max_tokens: int, temp: float, seed: int, timeout: float) -> tuple[str, str]:
        if pid == self.local.peer_id:
            if lora:
                self.local.engine.swap_lora(lora)
            out = self.local.engine.generate(prompt, max_tokens=max_tokens, temperature=temp, seed=seed, n_samples=1)
            return pid, out[0] if out else ""

        url = self.peer_urls[pid]
        # Prefix-hash caching: send only 16-byte hash after peer caches pinned_goal!
        payload: dict[int, Any] = {3: prompt, 5: max_tokens, 6: temp, 7: seed}
        if lora:
            payload[4] = lora
        if (pid, wm.prefix_hash) in self._known_prefixes:
            payload[8] = wm.prefix_hash
        else:
            payload[9] = wm.prefix_bytes

        code, data, _, _ = self.client.request(url, "POST", "/t", obj=payload, timeout=timeout)
        if code == 409 and isinstance(data, dict) and data.get(0) == "prefix_miss":
            payload.pop(8, None)
            payload[9] = wm.prefix_bytes
            code, data, _, _ = self.client.request(url, "POST", "/t", obj=payload, timeout=timeout)
        if code != 200 or not isinstance(data, dict):
            raise RuntimeError(f"worker_{pid}_failed:{code}")
        self._known_prefixes.add((pid, wm.prefix_hash))
        return pid, str(data.get(1, ""))

    # ------------------------------------------------------------------
    # Mode 1: fanout_same (leaderless failover + fast-chip handoff + voting + violation-only repair)
    # ------------------------------------------------------------------
    def fanout_same(
        self,
        pinned_goal: str,
        prompt: str,
        lora: str | None = None,
        verifier: Callable[[str], dict[str, Any]] | None = None,
        max_tokens: int = 64,
        timeout: float = 5.0,
        allow_handoff: bool = True,
        repair_on_fail: bool = False,
    ) -> dict[str, Any]:
        alive = self.discover_health(timeout=min(timeout, 1.5))
        # Optional fast-chip coordinator handoff (e.g., phone -> desktop GPU)
        handed_off_to = None
        if allow_handoff:
            fastest = max(alive.items(), key=lambda kv: kv[1].get(1, 0))
            if fastest[0] != self.local.peer_id and fastest[1].get(1, 0) >= self.local.speed_score * 2:
                handed_off_to = fastest[0]

        wm = LightWM(pinned_goal)
        wm.set_subtask(prompt)
        targets = list(alive.keys())
        candidates: list[tuple[str, str]] = []
        failed_peers: list[str] = []

        # Round 1: STRICT zero-visibility parallel fan-out (Interaction Tax rule, arXiv:2608.23541)
        with ThreadPoolExecutor(max_workers=max(len(targets), 1)) as pool:
            futs = {
                pool.submit(self._call_worker, pid, wm, prompt, lora, max_tokens, 0.25 * (idx % 3), idx, timeout): pid
                for idx, pid in enumerate(targets)
            }
            for fut in as_completed(futs):
                pid = futs[fut]
                try:
                    candidates.append(fut.result())
                except Exception:
                    failed_peers.append(pid)

        if not candidates:
            wm.clear_subtask()
            raise RuntimeError("all_peers_failed")

        # Deterministic verifier first; fallback to majority vote
        if verifier is not None:
            scored = []
            for pid, cand in candidates:
                v = verifier(cand)
                scored.append((bool(v.get("pass", False)), float(v.get("score", 0.0)), pid, cand, v))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best = scored[0]

            # Optional Round 2: Interaction Tax violation-only repair (ONLY when Round 1 failed
            # AND deterministic verifier returned a concrete error — NEVER share other peers' prose!)
            repair_rounds = 0
            repaired = False
            if repair_on_fail and not best[0]:
                err_msg = str(best[4].get("feedback", "")).strip()
                if err_msg:
                    repair_rounds = 1
                    repair_prompt = f"{prompt}\nFIX_VIOLATION: {err_msg[:160]}"
                    try:
                        r_pid, r_cand = self._call_worker(best[2], wm, repair_prompt, lora, max_tokens, 0.0, 99, timeout)
                        rv = verifier(r_cand)
                        r_entry = (bool(rv.get("pass", False)), float(rv.get("score", 0.0)), r_pid, r_cand, rv)
                        if (r_entry[0], r_entry[1]) > (best[0], best[1]):
                            best = r_entry
                            repaired = True
                    except Exception:
                        pass

            wm.clear_subtask()
            return {
                "winner": best[3],
                "winner_peer": best[2],
                "pass": best[0],
                "score": best[1],
                "feedback": str(best[4].get("feedback", "")),
                "handed_off_to": handed_off_to,
                "responded": len(candidates),
                "failed_peers": failed_peers,
                "repair_rounds": repair_rounds,
                "repaired": repaired,
                "candidates": [(pid, cand, ok, sc) for ok, sc, pid, cand, _ in scored],
            }

        wm.clear_subtask()
        counts = Counter(c for _, c in candidates)
        winner, votes = counts.most_common(1)[0]
        return {
            "winner": winner,
            "votes": votes,
            "handed_off_to": handed_off_to,
            "responded": len(candidates),
            "failed_peers": failed_peers,
            "repair_rounds": 0,
            "repaired": False,
        }

    # ------------------------------------------------------------------
    # Entropy-Gated Smart Escalation (Plain Output Entropy H(p_3), 0.896 AUROC)
    # ------------------------------------------------------------------
    def escalate_on_entropy(
        self,
        pinned_goal: str,
        prompt: str,
        entropy_threshold: float = 0.45,
        max_entropy_threshold: float | None = None,
        lora: str | None = None,
        verifier: Callable[[str], dict[str, Any]] | None = None,
        max_tokens: int = 64,
        timeout: float = 5.0,
        allow_handoff: bool = True,
        repair_on_fail: bool = False,
    ) -> dict[str, Any]:
        """Runs 1 local node first (0 network bytes). Escalates to fanout_same ONLY when H(p_3) spikes or verifier fails."""
        tx_before = self.client.tx_bytes
        if lora:
            self.local.engine.swap_lora(lora)
        if hasattr(self.local.engine, "generate_with_metrics"):
            outs, metrics = self.local.engine.generate_with_metrics(
                prompt, max_tokens=max_tokens, temperature=0.0, seed=0, n_samples=1
            )
        else:
            outs = self.local.engine.generate(prompt, max_tokens=max_tokens, temperature=0.0, seed=0, n_samples=1)
            metrics = dict(getattr(self.local.engine, "last_metrics", {"mean_entropy": 0.0, "max_entropy": 0.0}))

        local_out = outs[0] if outs else ""
        h_mean = float(metrics.get("mean_entropy", 0.0))
        h_max = float(metrics.get("max_entropy", 0.0))

        uncertain = h_mean > entropy_threshold or (
            max_entropy_threshold is not None and h_max > max_entropy_threshold
        )

        local_v = verifier(local_out) if verifier is not None else None
        local_pass = bool(local_v.get("pass", False)) if local_v is not None else True

        if not uncertain and local_pass:
            out_dict: dict[str, Any] = {
                "winner": local_out,
                "winner_peer": self.local.peer_id,
                "escalated": False,
                "local_mean_entropy": h_mean,
                "local_max_entropy": h_max,
                "responded": 1,
                "wire_tx_bytes": self.client.tx_bytes - tx_before,
            }
            if local_v is not None:
                out_dict["pass"] = True
                out_dict["score"] = float(local_v.get("score", 1.0))
            return out_dict

        # Uncertain or local check failed -> wake the swarm!
        swarm_res = self.fanout_same(
            pinned_goal=pinned_goal,
            prompt=prompt,
            lora=lora,
            verifier=verifier,
            max_tokens=max_tokens,
            timeout=timeout,
            allow_handoff=allow_handoff,
            repair_on_fail=repair_on_fail,
        )
        swarm_res["escalated"] = True
        swarm_res["local_mean_entropy"] = h_mean
        swarm_res["local_max_entropy"] = h_max
        swarm_res["escalation_reason"] = "high_entropy" if uncertain else "verifier_failed"
        swarm_res["wire_tx_bytes"] = self.client.tx_bytes - tx_before
        return swarm_res

    # ------------------------------------------------------------------
    # Mode 2: fanout_shards (map-reduce + automatic 2-level tree merge)
    # ------------------------------------------------------------------
    def fanout_shards(self, pinned_goal: str, shards: list[str], group_size: int = 8, timeout: float = 5.0) -> dict[str, Any]:
        alive = list(self.discover_health(timeout=1.5).keys())
        wm = LightWM(pinned_goal)
        partials: list[str] = []
        with ThreadPoolExecutor(max_workers=max(len(alive), 1)) as pool:
            futs = [
                pool.submit(self._call_worker, alive[i % len(alive)], wm, shard, None, 64, 0.0, i, timeout)
                for i, shard in enumerate(shards)
            ]
            for fut in as_completed(futs):
                _, txt = fut.result()
                partials.append(txt)

        # 2-level tree merge when shard count exceeds group_size so coordinator stays under 32K tokens!
        levels = 1
        current = partials
        while len(current) > group_size:
            levels += 1
            grouped = ["\n".join(current[i : i + group_size]) for i in range(0, len(current), group_size)]
            next_level = []
            with ThreadPoolExecutor(max_workers=max(len(alive), 1)) as pool:
                futs = [
                    pool.submit(self._call_worker, alive[i % len(alive)], wm, f"MERGE:\n{g}", None, 64, 0.0, i, timeout)
                    for i, g in enumerate(grouped)
                ]
                for fut in as_completed(futs):
                    _, txt = fut.result()
                    next_level.append(txt)
            current = next_level

        _, final_out = self._call_worker(self.local.peer_id, wm, "FINAL_MERGE:\n" + "\n".join(current), None, 64, 0.0, 0, timeout)
        return {"merged": final_out, "shards": len(shards), "tree_levels": levels}

    # ------------------------------------------------------------------
    # Mode 2B: fanout_shards_claims (Typed Claim-Pair SQLite Contradiction Detector, arXiv:2611.22245)
    # ------------------------------------------------------------------
    def fanout_shards_claims(
        self,
        pinned_goal: str,
        shards: list[str],
        task_id: str | None = None,
        lora: str | None = None,
        max_tokens: int = 128,
        timeout: float = 5.0,
        synthesize_final: bool = True,
    ) -> dict[str, Any]:
        """Fans out shards to extract typed claims, isolates contradictions in SQLite (0 ms), then merges only clean facts + conflict pairs."""
        tid = task_id or f"claims_{int(time.time() * 1000)}"
        self.local.memory.clear_task_claims(tid)
        alive = list(self.discover_health(timeout=1.5).keys())
        wm = LightWM(pinned_goal)

        all_claims: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(len(alive), 1)) as pool:
            futs = {
                pool.submit(self._call_worker, alive[i % len(alive)], wm, shard, lora, max_tokens, 0.0, i, timeout): i
                for i, shard in enumerate(shards)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                _, txt = fut.result()
                all_claims.extend(parse_claim_tuples(txt, default_source=f"shard_{idx}"))

        rec_stats = self.local.memory.record_claims(tid, all_claims)
        t0 = time.perf_counter()
        report = self.local.memory.detect_claim_conflicts(tid)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        merged_out = ""
        if synthesize_final:
            # Feed ONLY pre-isolated conflict pairs + clean facts (never walls of raw shard prose!)
            brief = json.dumps(
                {"conflicts": report["conflicts"], "clean_facts": report["clean_facts"]},
                separators=(",", ":"),
            )
            _, merged_out = self._call_worker(
                self.local.peer_id, wm, f"FINAL_CLAIMS_MERGE:\n{brief}", lora, max_tokens, 0.0, 0, timeout
            )

        return {
            "task_id": tid,
            "shards": len(shards),
            "recorded": rec_stats,
            "total_claims": report["total_claims"],
            "conflicts": report["conflicts"],
            "clean_facts": report["clean_facts"],
            "detect_ms": detect_ms,
            "merged": merged_out,
        }

    # ------------------------------------------------------------------
    # Mode 3: fanout_devices (cross-device local file/MCP actions behind each peer's policy.json)
    # ------------------------------------------------------------------
    def fanout_devices(self, device_ops: list[dict[str, Any]], timeout: float = 5.0) -> dict[str, dict[str, Any]]:
        """Dispatches file ops (fs_list / fs_read / fs_write) to specific peers in parallel."""
        act_code = {"fs_list": 0, "fs_read": 1, "fs_write": 2}

        def _exec_one(op: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            pid = op["peer_id"]
            if pid == self.local.peer_id:
                if self.local.file_policy is None:
                    return pid, {"pass": False, "status": "denied", "feedback": "file_policy_disabled"}
                return pid, self.local.file_policy.dispatch_tool_call(op)
            url = self.peer_urls[pid]
            payload: dict[int, Any] = {0: act_code.get(op["action"], op["action"]), 1: op.get("path", "")}
            if "content" in op:
                payload[2] = op["content"]
            if op.get("patch_target") is not None:
                payload[3] = op["patch_target"]
            if "start_line" in op:
                payload[4] = op["start_line"]
            if op.get("end_line") is not None:
                payload[5] = op["end_line"]
            code, data, tx, rx = self.client.request(url, "POST", "/f", obj=payload, timeout=timeout)
            if code != 200 or not isinstance(data, dict):
                return pid, {"pass": False, "status": "error", "feedback": f"http_{code}:{data}"}
            data = dict(data)
            data["_wire_tx"] = tx
            data["_wire_rx"] = rx
            return pid, data

        results: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max(len(device_ops), 1)) as pool:
            futs = [pool.submit(_exec_one, op) for op in device_ops]
            for fut in as_completed(futs):
                pid, res = fut.result()
                results[pid] = res
        return results

    # ------------------------------------------------------------------
    # Mode 4: iterate_sim (closed-loop discovery + persistent TMAS dead-end table)
    # ------------------------------------------------------------------
    def iterate_sim(
        self,
        goal: str,
        baseline_candidate: str,
        verifier: Callable[[str], dict[str, Any]],
        rounds: int = 3,
        scope: str = "sim",
        repair_on_fail: bool = False,
    ) -> dict[str, Any]:
        best_cand = baseline_candidate
        best_score = float(verifier(baseline_candidate).get("score", 0.0))
        skipped_dead_ends = 0
        history = [{"round": 0, "score": best_score, "candidate": best_cand}]

        for r in range(1, rounds + 1):
            # Pull persistent TMAS dead-ends from SQLite so rounds & synced peers never repeat failed ideas
            known_de = [d["summary"] for d in self.local.memory.list_dead_ends(scope, limit=6)]
            prompt = f"GOAL:{goal}|BEST:{best_cand}|SCORE:{best_score:.3f}|AVOID:{';'.join(known_de)}|ROUND:{r}"

            def _dedup_verifier(cand: str) -> dict[str, Any]:
                nonlocal skipped_dead_ends
                if self.local.memory.has_dead_end(scope, cand):
                    skipped_dead_ends += 1
                    return {"pass": False, "score": -1e6, "feedback": "known_dead_end_skipped"}
                return verifier(cand)

            res = self.fanout_same(
                goal,
                prompt,
                verifier=_dedup_verifier,
                allow_handoff=False,
                repair_on_fail=repair_on_fail,
            )
            cand, sc = res["winner"], float(res.get("score", -1e9))

            # Record ALL non-improving candidates into compact TMAS dead_ends table (< 1 KB sync)
            for _, c_txt, _, c_sc in res.get("candidates", []):
                if c_sc <= best_score and c_sc > -1e5:
                    self.local.memory.record_dead_end(scope, c_txt, c_sc)

            if sc > best_score:
                best_cand, best_score = cand, sc
                self.local.memory.write_memory(scope, f"win.r{r}", f"candidate={cand} score={sc:.3f}", actor="small_model")
            else:
                if sc > -1e5:
                    self.local.memory.record_dead_end(scope, cand, sc)
                self.local.memory.write_memory(scope, f"deadend.r{r}", f"candidate={cand} score={sc:.3f}", actor="small_model")
            history.append({"round": r, "score": best_score, "candidate": best_cand})

        return {
            "best_candidate": best_cand,
            "best_score": best_score,
            "history": history,
            "dead_ends_logged": len(self.local.memory.list_dead_ends(scope, limit=64)),
            "skipped_dead_ends": skipped_dead_ends,
        }

    # ------------------------------------------------------------------
    # Conflict-Free Sync + Adaptive .evepack Hop Driver
    # ------------------------------------------------------------------
    def sync_from_peer(self, target_peer_id: str, since_rev: int = 0) -> dict[str, Any]:
        url = self.peer_urls[target_peer_id]
        code, data, tx, rx = self.client.request(url, "GET", f"/s?r={since_rev}")
        if code != 200:
            raise RuntimeError(f"sync_failed:{code}")
        mem_stats = self.local.memory.apply_compact_delta(data[0])
        de_stats = self.local.memory.apply_dead_ends_delta(data.get(2, [])) if isinstance(data, dict) else {"applied": 0, "blocked": 0}
        loras_synced = 0
        for lname, lh_bytes in data[1]:
            lhex = lh_bytes.hex()
            if not self.local.blobs.has_blob(lhex):
                c2, raw_l, tx2, rx2 = self.client.request(url, "GET", f"/b/{lhex}")
                tx += tx2
                rx += rx2
                if c2 == 200 and isinstance(raw_l, bytes):
                    ok, _, _ = self.local.blobs.install_lora(lname, raw_l, expected_base_sha256=self.local.engine.info()["base_sha256"])
                    if ok:
                        loras_synced += 1
        return {
            "memory": mem_stats,
            "dead_ends": de_stats,
            "loras_synced": loras_synced,
            "tx_bytes": tx,
            "rx_bytes": rx,
        }

    def hop_to_peer(
        self,
        target_peer_id: str,
        hop_id: str,
        token_ids: list[int],
        link_mbps: float = 200.0,
        target_tier: str = "laptop_cpu",
        same_backend: bool = True,
    ) -> dict[str, Any]:
        url = self.peer_urls[target_peer_id]
        mode = choose_hop_mode(link_mbps, target_tier, same_backend)
        base_b = bytes.fromhex(self.local.engine.info()["base_sha256"])
        loras = [(name, bytes.fromhex(h)) for h, name in self.local.blobs.list_loras().items()]
        delta_bytes = encode_frame(self.local.memory.export_compact_delta(0), use_cbor=True)

        manifest, blobs = build_compact_hop_offer(hop_id, self.local.peer_id, base_b, loras, delta_bytes, token_ids, mode)
        # Register local blobs so missing ones can be streamed
        for h, raw in blobs.items():
            self.local.blobs.put_blob(raw, expected_hex=h)

        c1, offer_resp, tx1, rx1 = self.client.request(url, "POST", "/p/o", obj=manifest)
        if c1 != 200:
            raise RuntimeError(f"hop_offer_rejected:{c1}:{offer_resp}")

        total_tx, total_rx = tx1, rx1
        needed_hashes = offer_resp[0]
        for h_bytes in needed_hashes:
            h_hex = h_bytes.hex()
            raw = self.local.blobs.get_blob(h_hex)
            c2, _, tx2, rx2 = self.client.request(url, "PUT", f"/p/b/{h_hex}", raw_body=raw)
            if c2 != 200:
                raise RuntimeError(f"hop_blob_failed:{c2}")
            total_tx += tx2
            total_rx += rx2

        c3, commit_resp, tx3, rx3 = self.client.request(url, "POST", "/p/c", obj={0: hop_id})
        if c3 != 200:
            raise RuntimeError(f"hop_commit_failed:{c3}:{commit_resp}")
        total_tx += tx3
        total_rx += rx3
        return {
            "status": commit_resp[0],
            "mode": mode,
            "offer_bytes": tx1,
            "blobs_sent": len(needed_hashes),
            "total_tx_bytes": total_tx,
            "total_rx_bytes": total_rx,
        }
