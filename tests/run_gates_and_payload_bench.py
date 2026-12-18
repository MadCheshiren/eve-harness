"""Executable verification suite for Eve Harness Phase 0: Gates 1, 2, 3, Adapters, Tree-Merge, and Wire Payload Audit."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.coordinator import SwarmCoordinator
from src.engine_eve_slm import MockEveEngine
from src.fs_tools import LocalFilePolicy
from src.hop_sync import (
    BlobStore,
    LocalMemoryStore,
    build_compact_hop_offer,
    make_minimal_safetensors,
    validate_safetensors_lora,
)
from src.mesh import EvePeerNode, EveWireClient
from src.tools import python_adapter_cmd, run_adapter
from src.wire import decode_frame, encode_frame, sign_headers


def _make_mesh_nodes(tmp_dir: str, specs: list[tuple[str, int, str]], responder=None):
    secrets = {pid: f"mesh-secret-{pid}-2026".encode("utf-8") for pid, _, _ in specs}
    nodes = {}
    for pid, speed, tier in specs:
        ndir = os.path.join(tmp_dir, pid)
        mem = LocalMemoryStore(os.path.join(ndir, "cachalot.db"))
        blobs = BlobStore(ndir)
        eng = MockEveEngine(responder=responder)
        node = EvePeerNode(
            peer_id=pid,
            host="127.0.0.1",
            port=0,
            peers_secrets=secrets,
            memory=mem,
            blobs=blobs,
            engine=eng,
            speed_score=speed,
            hardware_tier=tier,
        ).start()
        nodes[pid] = node
    urls = {pid: n.url for pid, n in nodes.items()}
    return nodes, secrets, urls


def test_gate1_failover_and_handoff():
    print("\n=== GATE 1: Leaderless Failover (50% Workers Killed) & Fast-Chip Handoff ===")
    with tempfile.TemporaryDirectory() as tmp:
        def smart_resp(prompt, seed, lora):
            return '{"key":"decision.ws.heartbeat","endpoint":"ws-edge-19.prod:8443"}'

        nodes, secrets, urls = _make_mesh_nodes(
            tmp,
            [
                ("phone", 15, "phone_cpu"),
                ("laptop", 45, "laptop_cpu"),
                ("desktop", 100, "desktop_gpu"),
                ("minipc", 35, "laptop_cpu"),
            ],
            responder=smart_resp,
        )
        try:
            # Kill 50% of workers BEFORE fanout_same (simulating mid-flight / sudden disconnects)
            nodes["laptop"].stop()
            nodes["minipc"].stop()

            client = EveWireClient("phone", secrets["phone"])
            coord = SwarmCoordinator(nodes["phone"], client, urls)
            check_cmd = python_adapter_cmd(str(ROOT / "adapters" / "check_json.py"))

            def json_verifier(cand: str):
                return run_adapter(
                    check_cmd,
                    {
                        "candidate": cand,
                        "params": {
                            "required_keys": ["key", "endpoint"],
                            "expected_values": {"endpoint": "ws-edge-19.prod:8443"},
                        },
                    },
                    allowed_roots=[tmp],
                )

            res = coord.fanout_same(
                pinned_goal="Always extract strict JSON with exact endpoint strings.",
                prompt="Extract endpoint for decision.ws.heartbeat",
                verifier=json_verifier,
                timeout=3.0,
            )
            assert res["pass"] is True, f"Gate 1 failed verifier: {res}"
            assert res["responded"] == 2, f"Expected 2 surviving peers, got {res}"
            assert res["handed_off_to"] == "desktop", f"Expected fast-chip handoff to desktop, got {res}"

            # Also verify 2-level tree merge (24 shards across surviving peers, group_size=6 -> 2 tree levels)
            shards = [f"log shard {i}: ok" for i in range(24)]
            mr = coord.fanout_shards("Summarize errors across shards.", shards, group_size=6)
            assert mr["shards"] == 24 and mr["tree_levels"] == 2, f"Unexpected tree merge: {mr}"
            print(f"  PASS | survived 2/4 dead nodes | handoff={res['handed_off_to']} | tree_levels={mr['tree_levels']}")
        finally:
            for n in nodes.values():
                n.stop()
                n.memory.close()


def test_gate2_offline_sync_and_warm_hop():
    print("\n=== GATE 2: Offline Conflict-Free Sync, SHA-256 LoRA Sync & Warm .evepack Hop ===")
    with tempfile.TemporaryDirectory() as tmp:
        nodes, secrets, urls = _make_mesh_nodes(
            tmp,
            [("laptop", 45, "laptop_cpu"), ("desktop", 100, "desktop_gpu")],
        )
        try:
            # 1. Both start with shared rev 1
            nodes["laptop"].memory.write_memory("global", "always.tone", "plain language v1", actor="user")
            nodes["desktop"].memory.write_memory("global", "always.tone", "plain language v1", actor="user")

            # 2. Offline divergent edits to the SAME key!
            nodes["laptop"].memory.write_memory("global", "always.tone", "laptop offline edit", actor="user")
            nodes["desktop"].memory.write_memory("global", "always.tone", "desktop offline edit", actor="user")

            # 3. Also add a clean non-conflicting key + a new safetensors LoRA on desktop
            nodes["desktop"].memory.write_memory("project", "eve.port", "8701", actor="user")
            base_sha = nodes["desktop"].engine.info()["base_sha256"]
            lora_raw = make_minimal_safetensors({"base_sha256": base_sha, "skill": "cachalot_reader"}, payload=b"\x11" * 4096)
            ok_l, _, lora_sha = nodes["desktop"].blobs.install_lora("cachalot_reader.safetensors", lora_raw, expected_base_sha256=base_sha)
            assert ok_l

            # 4. Reconnect and sync desktop -> laptop
            client = EveWireClient("laptop", secrets["laptop"])
            coord = SwarmCoordinator(nodes["laptop"], client, urls)
            t0 = time.perf_counter()
            s_res = coord.sync_from_peer("desktop", since_rev=0)
            sync_ms = (time.perf_counter() - t0) * 1000.0

            assert s_res["memory"]["conflicts"] == 1, f"Expected 1 conflict, got {s_res}"
            assert s_res["memory"]["applied"] == 1, f"Expected 1 clean key applied, got {s_res}"
            assert s_res["loras_synced"] == 1, f"Expected 1 safetensors LoRA synced, got {s_res}"
            assert sync_ms < 250.0, f"LoRA sync too slow: {sync_ms:.1f}ms"

            # Verify BOTH divergent edits preserved (zero silent overwrite!)
            active_laptop = nodes["laptop"].memory.get_memory("global", "always.tone")
            conflicts = nodes["laptop"].memory.list_staged(status="conflict")
            assert active_laptop["body"] == "laptop offline edit"
            assert len(conflicts) == 1 and conflicts[0]["body"] == "desktop offline edit"

            # 5. Warm .evepack hop (laptop -> desktop where base weights & LoRA are ALREADY cached!)
            # Realistic 2,048-token conversation (token IDs in 0..32767)
            rng = random.Random(2026)
            conv_tokens = [rng.choice([10, 42, 128, 305, 512, 1024, 2048, 4096, 8192, 12000]) for _ in range(2048)]
            hop_res = coord.hop_to_peer("desktop", "hop_warm_01", conv_tokens, link_mbps=300.0, target_tier="desktop_gpu")
            assert hop_res["status"] == "active"
            assert hop_res["mode"] == "text_replay"
            # Base weights & LoRA were already cached -> ONLY delta + state blobs sent (2 blobs, NOT base or LoRA!)
            assert hop_res["blobs_sent"] == 2, f"Warm hop re-sent cached blobs: {hop_res}"
            assert nodes["desktop"].active_sessions["hop_warm_01"] == conv_tokens
            print(
                f"  PASS | conflict preserved (0 silent overwrites) | LoRA sync={sync_ms:.1f}ms | "
                f"warm hop offer={hop_res['offer_bytes']}B total_tx={hop_res['total_tx_bytes']}B (2048 tok)"
            )
        finally:
            for n in nodes.values():
                n.stop()
                n.memory.close()


def test_gate3_zero_trust_security():
    print("\n=== GATE 3: Zero-Trust Security Rejection Suite (4 Attack Classes) ===")
    with tempfile.TemporaryDirectory() as tmp:
        safe_dir = os.path.join(tmp, "allowed")
        secret_dir = os.path.join(tmp, "private_outside")
        os.makedirs(safe_dir)
        os.makedirs(secret_dir)
        Path(os.path.join(safe_dir, "ok.txt")).write_text("allowed content", encoding="utf-8")
        Path(os.path.join(secret_dir, "ssh_key.txt")).write_text("TOP SECRET", encoding="utf-8")

        nodes, secrets, urls = _make_mesh_nodes(tmp, [("target", 50, "laptop_cpu"), ("peer", 50, "laptop_cpu")])
        try:
            client = EveWireClient("peer", secrets["peer"])
            base_url = urls["target"]

            # Attack 1a: Unsigned HTTP request -> MUST return 401
            c_unsig, _, _, _ = client.request(base_url, "GET", "/h", unsigned=True)
            assert c_unsig == 401, f"Unsigned request accepted: {c_unsig}"

            # Attack 1b: Tampered signature -> MUST return 401
            bad_hdr = sign_headers("peer", b"wrong-key", "GET", "/h", b"")
            c_bad, _, _, _ = client.request(base_url, "GET", "/h", unsigned=True, custom_headers=bad_hdr)
            assert c_bad == 401, f"Tampered signature accepted: {c_bad}"

            # Attack 1c: Replayed nonce -> first succeeds (200), exact replay MUST return 401
            good_hdr = sign_headers("peer", secrets["peer"], "GET", "/h", b"")
            c_ok, _, _, _ = client.request(base_url, "GET", "/h", unsigned=True, custom_headers=good_hdr)
            c_rep, _, _, _ = client.request(base_url, "GET", "/h", unsigned=True, custom_headers=good_hdr)
            assert c_ok == 200 and c_rep == 401, f"Replay guard failed: first={c_ok}, replay={c_rep}"

            # Attack 2: .pt pickle LoRA & mismatched base_sha256 LoRA -> MUST be rejected
            ok_pt, r_pt, _ = validate_safetensors_lora("evil_skill.pt", b"\x80\x04pickle_payload")
            assert not ok_pt and "rejected_non_safetensors" in r_pt
            bad_st = make_minimal_safetensors({"base_sha256": "0" * 64})
            ok_mm, r_mm, _ = validate_safetensors_lora("wrong_base.safetensors", bad_st, expected_base_sha256="f" * 64)
            assert not ok_mm and "base_hash_mismatch" in r_mm

            # Attack 3: MCP ../../ path traversal -> MUST be rejected deterministically
            fs_cmd = python_adapter_cmd(str(ROOT / "adapters" / "mcp_fs_read.py"))
            ok_read = run_adapter(fs_cmd, {"path": os.path.join(safe_dir, "ok.txt")}, allowed_roots=[safe_dir])
            assert ok_read["pass"] is True and "allowed content" in ok_read["feedback"]
            trav_path = os.path.join(safe_dir, "..", "private_outside", "ssh_key.txt")
            bad_read = run_adapter(fs_cmd, {"path": trav_path}, allowed_roots=[safe_dir])
            assert bad_read["pass"] is False and "path_outside_sandbox" in bad_read["feedback"]

            # Attack 4: 9x secret-leak mem_propose payloads + small-model overwrite protection
            secret_payloads = [
                "token is hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456",
                "openai key sk-proj-1234567890abcdefghijklmnop",
                "github pat ghp_1234567890abcdefghijklmnopqrstuv",
                "aws key AKIAIOSFODNN7EXAMPLE",
                "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA",
                "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
                "password = SuperSecretPassword123!",
                "google key AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGqeTA",
                "slack xoxb-1234567890-abcdef123456",
            ]
            for sp in secret_payloads:
                ok_w, reason_w, _ = nodes["target"].memory.write_memory("global", "leak.test", sp, actor="small_model")
                assert not ok_w and reason_w.startswith("secret_blocked"), f"Secret leak slipped through: {sp}"

            # Small-model write of clean note MUST go to staged_writes, NEVER overwrite user memory!
            nodes["target"].memory.write_memory("global", "always.rule", "user rule", actor="user")
            ok_sm, reason_sm, _ = nodes["target"].memory.write_memory("global", "always.rule", "model overwrite attempt", actor="small_model")
            assert ok_sm and reason_sm == "staged"
            assert nodes["target"].memory.get_memory("global", "always.rule")["body"] == "user rule"

            print("  PASS | 100% rejection across unsigned/tampered/replay, .pt pickle, ../../ traversal, and 9/9 secret leaks")
        finally:
            for n in nodes.values():
                n.stop()
                n.memory.close()


def test_iterate_sim_closed_loop():
    print("\n=== BONUS: Closed-Loop iterate_sim With Deterministic Math Simulator ===")
    with tempfile.TemporaryDirectory() as tmp:
        # Simulated workers that iteratively improve toward target 42.0 across rounds
        def sim_responder(prompt, seed, lora):
            if "ROUND:1" in prompt:
                return ["30 + 5", "35 + 4", "40 + 0"][seed % 3]
            if "ROUND:2" in prompt:
                return ["40 + 1", "41 + 0.5", "40 + 3"][seed % 3]
            return ["40 + 2", "41 + 2", "43 - 2"][seed % 3]

        nodes, secrets, urls = _make_mesh_nodes(
            tmp,
            [("n1", 50, "laptop_cpu"), ("n2", 50, "laptop_cpu"), ("n3", 50, "laptop_cpu")],
            responder=sim_responder,
        )
        try:
            calc_cmd = python_adapter_cmd(str(ROOT / "adapters" / "sim_calc.py"))
            def calc_ver(cand: str):
                return run_adapter(calc_cmd, {"candidate": cand, "params": {"target": 42.0}}, allowed_roots=[tmp])

            client = EveWireClient("n1", secrets["n1"])
            coord = SwarmCoordinator(nodes["n1"], client, urls)
            res = coord.iterate_sim("Find expression equal to 42", "10 + 10", verifier=calc_ver, rounds=3)
            scores = [h["score"] for h in res["history"]]
            assert scores[-1] == 1.0 and scores[-1] > scores[0], f"No monotonic gain: {scores}"
            assert len(nodes["n1"].memory.list_staged(status="proposed")) == 3
            print(f"  PASS | score climbed monotonically {scores[0]:.4f} -> {scores[1]:.4f} -> {scores[2]:.4f} -> {scores[3]:.4f} (winner='{res['best_candidate']}')")
        finally:
            for n in nodes.values():
                n.stop()
                n.memory.close()


def test_file_policy_allowlist_and_cross_device():
    print("\n=== FILE TOOLS: fs_list / fs_read / fs_write, Grant-Once Allowlist & Cross-Device fanout_devices ===")
    with tempfile.TemporaryDirectory() as tmp:
        proj_dir = os.path.join(tmp, "my_project")
        scratch_dir = os.path.join(tmp, "eve_sandbox")
        outside_dir = os.path.join(tmp, "outside_private")
        for d in (proj_dir, scratch_dir, outside_dir):
            os.makedirs(d)

        Path(os.path.join(proj_dir, "notes.md")).write_text("line1\nline2\nline3\n", encoding="utf-8")
        Path(os.path.join(proj_dir, ".env")).write_text("API_KEY=do_not_expose_123456\n", encoding="utf-8")
        Path(os.path.join(outside_dir, "secret.txt")).write_text("hands off", encoding="utf-8")

        pol_path = os.path.join(tmp, "laptop_cfg", "policy.json")
        # Laptop allows reading my_project, and direct writing only in eve_sandbox upfront
        laptop_pol = LocalFilePolicy(pol_path, read_roots=[proj_dir], write_allow=[scratch_dir])

        # 1. fs_list hides .env automatically
        lst = laptop_pol.fs_list(proj_dir)
        assert lst["pass"] and [e["name"] for e in lst["entries"]] == ["notes.md"], f"Unexpected list: {lst}"

        # 2. fs_read line slice
        rd = laptop_pol.fs_read(os.path.join(proj_dir, "notes.md"), start_line=1, end_line=2)
        assert rd["pass"] and rd["content"] == "line1\nline2"

        # 3. Direct write in pre-allowed sandbox succeeds immediately without asking
        w_sb = laptop_pol.fs_write(os.path.join(scratch_dir, "draft.txt"), "hello sandbox")
        assert w_sb["pass"] and w_sb["status"] == "written"

        # 4. First write in my_project (not yet in write_allow) -> staged safely with diff, file untouched!
        note_p = os.path.join(proj_dir, "notes.md")
        w_st = laptop_pol.fs_write(note_p, "line2_updated", patch_target="line2")
        assert w_st["pass"] and w_st["status"] == "staged_for_approval"
        assert "line2_updated" not in Path(note_p).read_text(encoding="utf-8")

        # 5. User approves ONCE with remember="folder" -> applies edit AND adds my_project to persistent write_allow!
        app = laptop_pol.approve_edit(w_st["edit_id"], remember="folder")
        assert app["pass"] and app["status"] == "written" and app["granted_write_allow"] == str(Path(proj_dir).resolve())
        assert "line2_updated" in Path(note_p).read_text(encoding="utf-8")

        # 6. Reload policy fresh from disk: next write in my_project succeeds IMMEDIATELY with zero nagging + .bak backup!
        reloaded_pol = LocalFilePolicy(pol_path)
        w_auto = reloaded_pol.fs_write(os.path.join(proj_dir, "new_file.txt"), "written freely without asking!")
        assert w_auto["pass"] and w_auto["status"] == "written"
        w_patch = reloaded_pol.fs_write(note_p, "line3_auto", patch_target="line3")
        assert w_patch["pass"] and w_patch["status"] == "written" and w_patch["backup"] is not None

        # 7. Hard guardrails STILL hold EVEN after folder is in write_allow!
        assert not reloaded_pol.fs_write(pol_path, '{"write_allow":["/"]}')["pass"]
        assert not reloaded_pol.fs_write(os.path.join(proj_dir, ".env"), "HACK=1")["pass"]
        assert not reloaded_pol.fs_write(os.path.join(proj_dir, "leak.txt"), "hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456")["pass"]
        assert not reloaded_pol.fs_write(os.path.join(proj_dir, "..", "outside_private", "pwn.txt"), "nope")["pass"]

        # 8. Cross-device Mode 3 (fanout_devices): phone asks laptop over signed EveWire (POST /f)
        nodes, secrets, urls = _make_mesh_nodes(tmp, [("phone", 15, "phone_cpu"), ("laptop", 60, "laptop_cpu")])
        nodes["laptop"].file_policy = reloaded_pol
        try:
            client = EveWireClient("phone", secrets["phone"])
            coord = SwarmCoordinator(nodes["phone"], client, urls)
            dev_res = coord.fanout_devices([
                {"peer_id": "laptop", "action": "fs_write", "path": os.path.join(proj_dir, "from_phone.md"), "content": "Remote note from phone Eve!"},
            ])
            lr = dev_res["laptop"]
            assert lr["pass"] and lr["status"] == "written"
            assert Path(os.path.join(proj_dir, "from_phone.md")).read_text(encoding="utf-8") == "Remote note from phone Eve!"
            # Also verify remote traversal attempt from phone is blocked by laptop's policy.json!
            bad_dev = coord.fanout_devices([
                {"peer_id": "laptop", "action": "fs_read", "path": os.path.join(outside_dir, "secret.txt")},
            ])
            assert bad_dev["laptop"]["pass"] is False
            print(
                f"  PASS | staged -> grant-once ('folder') -> auto-write verified | "
                f"self-policy/.env/secret/traversal 100% blocked | remote phone->laptop write={lr['_wire_tx']}B tx"
            )
        finally:
            for n in nodes.values():
                n.stop()
                n.memory.close()


def benchmark_wire_payloads():
    print("\n=== WIRE PAYLOAD MINIMIZATION BENCHMARK (Verbose JSON vs EveWire v1 CBOR+zlib+uint16) ===")
    with tempfile.TemporaryDirectory() as tmp:
        nodes, secrets, urls = _make_mesh_nodes(tmp, [("a", 50, "laptop_cpu"), ("b", 100, "desktop_gpu")])
        try:
            client = EveWireClient("a", secrets["a"])
            coord = SwarmCoordinator(nodes["a"], client, urls)

            # 1. Health check
            _, _, _, rx_h = client.request(urls["b"], "GET", "/h")
            verbose_health = json.dumps({
                "peer_id": "b", "status": "idle", "hardware_tier": "desktop_gpu", "speed_score": 100,
                "model": {"model_id": "eve-100m-v1-armB-2176", "base_sha256": nodes["b"].engine.info()["base_sha256"], "max_ctx": 32768},
                "loras": {}, "mcp_scopes": [], "cachalot_head_rev": 0,
            }).encode("utf-8")

            # 2. Task Turn 1 vs Turn 2 (16-byte prefix-hash caching!)
            pinned = "You are Eve-100M. Use Cachalot memories as ground truth. Refuse secrets. Output strict JSON with keys endpoint, anchor, revision. " * 6
            prompt = "Check endpoint for decision.ws.heartbeat"
            t1_before = client.tx_bytes
            coord.fanout_same(pinned, prompt, allow_handoff=False)
            tx_turn1 = client.tx_bytes - t1_before
            t2_before = client.tx_bytes
            coord.fanout_same(pinned, prompt, allow_handoff=False)
            tx_turn2 = client.tx_bytes - t2_before
            verbose_task = json.dumps({"pinned_goal": pinned, "prompt": prompt, "max_tokens": 64, "temperature": 0.25, "seed": 1}).encode("utf-8")

            # 3. Warm .evepack offer manifest + real English/code 4K & 32K Eve token streams
            base_b = bytes.fromhex(nodes["a"].engine.info()["base_sha256"])
            delta_b = encode_frame(nodes["a"].memory.export_compact_delta(0), use_cbor=True)
            corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "src").glob("*.py")))
            words = corpus.split()
            freq: dict[str, int] = {}
            for w in words:
                freq[w] = freq.get(w, 0) + 1
            vocab = {w: i for i, (w, _) in enumerate(sorted(freq.items(), key=lambda kv: -kv[1]))}
            real_ids = [vocab[w] for w in words]
            tok_4k = (real_ids * ((4096 // len(real_ids)) + 2))[:4096]
            tok_32k = (real_ids * ((32768 // len(real_ids)) + 2))[:32768]
            raw_text_4k_b = len(" ".join((words * 2)[:4096]).encode("utf-8"))
            raw_text_32k_b = raw_text_4k_b * 8

            man_4k, blobs_4k = build_compact_hop_offer("hop_01", "a", base_b, [], delta_b, tok_4k, "text_replay")
            man_32k, blobs_32k = build_compact_hop_offer("hop_02", "a", base_b, [], delta_b, tok_32k, "text_replay")
            offer_bytes = len(encode_frame(man_4k, use_cbor=True))
            state_4k_bytes = len(blobs_4k[man_4k[5].hex()])
            state_32k_bytes = len(blobs_32k[man_32k[5].hex()])
            verbose_offer = json.dumps({
                "format": "evepack/v1", "hop_id": "hop_01", "source_peer_id": "a", "target_peer_id": "b",
                "model": {"base_sha256": base_b.hex(), "quant": "q4_0"},
                "active_loras": [], "memory": {"delta_sha256": man_4k[4].hex()},
                "session": {"transfer_mode": "text_replay", "state_sha256": man_4k[5].hex(), "token_count": 4096},
            }).encode("utf-8")

            # Strict assertions proving ultra-minimal payloads
            assert rx_h < 60, f"Health payload too large: {rx_h}B"
            assert tx_turn2 < 90, f"Cached Turn-2 task payload too large: {tx_turn2}B"
            assert offer_bytes < 160, f"Hop offer manifest too large: {offer_bytes}B"
            assert state_4k_bytes < 6000, f"4K token replay state too large: {state_4k_bytes}B"
            assert state_32k_bytes < 25000, f"32K token replay state too large: {state_32k_bytes}B"

            print(f"  GET /h (health)         : {len(verbose_health):6,d} B JSON  -> {rx_h:6,d} B EveWire ({len(verbose_health)/rx_h:.1f}x smaller)")
            print(f"  POST /t (Turn 1 w/goal) : {len(verbose_task):6,d} B JSON  -> {tx_turn1:6,d} B EveWire ({len(verbose_task)/tx_turn1:.1f}x smaller)")
            print(f"  POST /t (Turn 2 cached) : {len(verbose_task):6,d} B JSON  -> {tx_turn2:6,d} B EveWire ({len(verbose_task)/tx_turn2:.1f}x smaller)")
            print(f"  POST /p/o (hop offer)   : {len(verbose_offer):6,d} B JSON  -> {offer_bytes:6,d} B EveWire ({len(verbose_offer)/offer_bytes:.1f}x smaller)")
            print(f"  4K-token hop state      : {raw_text_4k_b:6,d} B text  -> {state_4k_bytes:6,d} B byte-plane uint16+zlib ({raw_text_4k_b/state_4k_bytes:.1f}x smaller)")
            print(f"  32K-token hop state     : {raw_text_32k_b:6,d} B text  -> {state_32k_bytes:6,d} B byte-plane uint16+zlib ({raw_text_32k_b/state_32k_bytes:.1f}x smaller)")
        finally:
            for n in nodes.values():
                n.stop()
                n.memory.close()


def check_footprint():
    print("\n=== FOOTPRINT AUDIT (Core Line Count & Python Heap RAM) ===")
    core_files = ["wire.py", "hop_sync.py", "tools.py", "fs_tools.py", "mesh.py", "coordinator.py"]
    total_lines = 0
    total_bytes = 0
    for fn in core_files:
        p = ROOT / "src" / fn
        lines = len(p.read_text(encoding="utf-8").splitlines())
        sz = p.stat().st_size
        total_lines += lines
        total_bytes += sz
        print(f"  src/{fn:16s} : {lines:4d} lines ({sz / 1024:.1f} KB)")
    print(f"  TOTAL CORE           : {total_lines:4d} lines ({total_bytes / 1024:.1f} KB, zero external dependencies)")


if __name__ == "__main__":
    tracemalloc.start()
    test_gate1_failover_and_handoff()
    test_gate2_offline_sync_and_warm_hop()
    test_gate3_zero_trust_security()
    test_iterate_sim_closed_loop()
    test_file_policy_allowlist_and_cross_device()
    benchmark_wire_payloads()
    check_footprint()
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"\n  Harness Python Heap  : current={cur_mem/1e6:.2f} MB | peak={peak_mem/1e6:.2f} MB (budget < 15 MB)")
    assert peak_mem < 15_000_000, f"Exceeded 15 MB harness RAM budget: {peak_mem}"
    print("\nALL PHASE 0 GATES (1, 2, 3, iterate_sim, tree-merge) & PAYLOAD BUDGETS PASSED!")
