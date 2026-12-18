"""Leaderless per-task coordinator, LightWM two-box memory, all 4 swarm modes, and adaptive hop driver."""

from __future__ import annotations

import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from .hop_sync import BlobStore, LocalMemoryStore, build_compact_hop_offer, choose_hop_mode
from .mesh import EvePeerNode, EveWireClient
from .wire import encode_frame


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
    # Mode 1: fanout_same (leaderless failover + fast-chip handoff + voting)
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
        wm.clear_subtask()

        if not candidates:
            raise RuntimeError("all_peers_failed")

        # Deterministic verifier first; fallback to majority vote
        if verifier is not None:
            scored = []
            for pid, cand in candidates:
                v = verifier(cand)
                scored.append((bool(v.get("pass", False)), float(v.get("score", 0.0)), pid, cand, v))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best = scored[0]
            return {
                "winner": best[3],
                "winner_peer": best[2],
                "pass": best[0],
                "score": best[1],
                "handed_off_to": handed_off_to,
                "responded": len(candidates),
                "failed_peers": failed_peers,
            }

        counts = Counter(c for _, c in candidates)
        winner, votes = counts.most_common(1)[0]
        return {
            "winner": winner,
            "votes": votes,
            "handed_off_to": handed_off_to,
            "responded": len(candidates),
            "failed_peers": failed_peers,
        }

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
    # Mode 4: iterate_sim (closed-loop discovery + Cachalot dead-end log)
    # ------------------------------------------------------------------
    def iterate_sim(
        self,
        goal: str,
        baseline_candidate: str,
        verifier: Callable[[str], dict[str, Any]],
        rounds: int = 3,
        scope: str = "sim",
    ) -> dict[str, Any]:
        best_cand = baseline_candidate
        best_score = float(verifier(baseline_candidate).get("score", 0.0))
        dead_ends: list[str] = []
        history = [{"round": 0, "score": best_score, "candidate": best_cand}]

        for r in range(1, rounds + 1):
            prompt = f"GOAL:{goal}|BEST:{best_cand}|SCORE:{best_score:.3f}|AVOID:{','.join(dead_ends[-4:])}|ROUND:{r}"
            res = self.fanout_same(goal, prompt, verifier=verifier, allow_handoff=False)
            cand, sc = res["winner"], float(res.get("score", -1e9))
            if sc > best_score:
                best_cand, best_score = cand, sc
                self.local.memory.write_memory(scope, f"win.r{r}", f"candidate={cand} score={sc:.3f}", actor="small_model")
            else:
                dead_ends.append(cand[:32])
                self.local.memory.write_memory(scope, f"deadend.r{r}", f"candidate={cand} score={sc:.3f}", actor="small_model")
            history.append({"round": r, "score": best_score, "candidate": best_cand})
        return {"best_candidate": best_cand, "best_score": best_score, "history": history}

    # ------------------------------------------------------------------
    # Conflict-Free Sync + Adaptive .evepack Hop Driver
    # ------------------------------------------------------------------
    def sync_from_peer(self, target_peer_id: str, since_rev: int = 0) -> dict[str, Any]:
        url = self.peer_urls[target_peer_id]
        code, data, tx, rx = self.client.request(url, "GET", f"/s?r={since_rev}")
        if code != 200:
            raise RuntimeError(f"sync_failed:{code}")
        mem_stats = self.local.memory.apply_compact_delta(data[0])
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
        return {"memory": mem_stats, "loras_synced": loras_synced, "tx_bytes": tx, "rx_bytes": rx}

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
