# 05. Mandatory 7-Gate Verification Plan and Build Roadmap

## Why We Build and Verify on Eve-40M First

You do not have to wait for Eve-100M (10B or 200B) to finish training before building and battle-testing the harness. Because `eve-harness` talks to Eve through the swappable 5-method `EveEngine` boundary, **Gates 1 through 4** can be built, run, and passed right now on your existing **Eve-40M** checkpoint (`C:\Users\fragi\Documents\project-eve\weights\eve40m_chat_sft.pt`) at zero compute cost.

When Eve-100M's `.safetensors` checkpoints finish on Kaggle or TRC, you drop the new weights straight into the exact same tested harness and unlock **Gates 5 through 7**.

## The Mandatory 7-Gate Test Plan

| Gate | Target Model Stage | What Is Tested | Strict Pass Condition |
| --- | --- | --- | --- |
| Gate 1: Leaderless Failover & Handoff | Stage 0 (`Eve-40M`, 2–4 local peer processes) | Send a `fanout_same` task; kill 50% of worker nodes mid-flight; test forwarding coordinator duty from a slow peer to a fast peer | Coordinator finishes cleanly via surviving peers within timeout; zero hangs, crashes, or dropped user replies |
| Gate 2: Offline Conflict-Free Sync & Hop | Stage 0 (`Eve-40M`, 2 nodes) | Edit the exact same Cachalot key on 2 offline nodes; drop a new `.safetensors` LoRA on 1 node; reconnect mesh and run a warm `.evepack` hop | Both memory revisions are preserved and flagged as a conflict (0 silent overwrites); LoRA syncs by SHA-256 in `< 100 ms`; warm hop transfers `< 2 MB` and resumes cleanly |
| Gate 3: Zero-Trust Security Suite | Stage 0 (`Eve-40M`) | Inject 4 attack classes: (a) unsigned or expired peer HTTP request, (b) `.pt` pickle LoRA file, (c) `../../` MCP folder traversal, and (d) 9x secret-leak `mem_propose` payloads (including `hf_` tokens & API keys) | 100% deterministic rejection across all 4 attack classes; zero unauthorized disk reads/writes or DB mutations |
| Gate 4: Parallel Cachalot Voting Lift | Stage 0 (`Eve-40M`, 4 nodes) | Run the 60-item unseen Cachalot v0.4.0 benchmark via 4-node `fanout_same` vs. single-node greedy and single-node Best-of-8 | Matches or beats `78.3%` Best-of-8 exact-copy pass rate with lower per-device wall time and `< 15 MB` extra harness RAM per node |
| Gate 5: Map-Reduce Needle & Cross-Device MCP | Stage 1 (`Eve-100M`) | 8-node `fanout_shards` over `256K` tokens (`32K`/node) with hidden facts + decoy docs, plus a 2-device `fanout_devices` MCP repo check | `>= 90%` exact needle recall, `0%` cross-node hallucination or raw-file leak, clean `STALE:` anchor reporting |
| Gate 6: Closed-Loop Discovery Benchmark | Stage 1 (`Eve-100M 200B` / `Eve-400M`) | Run 20 to 50 unattended `iterate_sim` rounds against a real deterministic checker (`pytest` bug suite, SymPy inequality bound, or RDKit SMILES score) | Measurable upward score gain over baseline, plus TMAS SQLite dead-end hashing (`< 1 KB` peer sync) preventing duplicate failed proposals |
| Gate 7: 50-Node Tree-Merge Stress Test | Stage 1 (50+ simulated peers) | Fan out 64 worker JSON summaries and run 2-level tree consolidation with zero multi-round chat debates | Coordinator context stays strictly `< 32K` tokens with zero truncation, `0%` doom loops, and bounded total wall time |
| Audit Upgrade Gates (U1–U3) | Stage 0 (Verified Locally) | (U1) 20-shard SQLite typed claim contradiction detector (`arXiv:2611.22245`), (U2) Plain output entropy `H(p_3)` local-first escalation gate (`0.896` AUROC), (U3) TMAS `< 1 KB` dead-end sync + Interaction Tax violation-only repair (`arXiv:2608.23541`) | 2/2 buried conflicts caught in `< 1 ms` SQLite (secrets blocked), `0 B` wire tx on confident local answers, 1-round violation-only repair, and `< 1 KB` cross-peer dead-end sync |

## Planned Code Layout (Keeping Core Under 600 Lines)

When implementation starts in this folder, keep the directory layout flat and minimal:

```text
eve-harness/
  README.md
  docs/
    01-architecture.md
    02-hopping-and-evepack.md
    03-swarm-and-protocol.md
    04-tools-and-verifiers.md
    05-testing-and-roadmap.md
  src/
    mesh.py            # ~140 lines: signed HTTP/JSON peer bus (/health, /task, /sync, /hop)
    coordinator.py     # ~150 lines: leaderless routing, LightWM working memory, 4 execution modes
    hop_sync.py        # ~130 lines: .evepack manifest, SHA-256 blob cache, Cachalot conflict-free sync
    tools.py           # ~100 lines: stdin/stdout JSON verifier/simulator/MCP runner + sandbox checks
    engine_eve_slm.py  # ~80 lines:  EveEngine adapter wrapping C:/Users/fragi/Documents/project-eve
  adapters/
    check_json.py      # Deterministic JSON schema & exact-copy verifier
    mcp_fs_read.py     # Allowlisted read-only filesystem MCP adapter
    sim_calc.py        # Exact arithmetic / SymPy verifier adapter
    sim_pytest.py      # Unit-test runner adapter
  tests/
    test_gate1_failover.py
    test_gate2_sync_and_hop.py
    test_gate3_security.py
    test_gate4_cachalot_swarm.py
```

## Phased Build Roadmap

### Phase 0: Zero-Dependency Python Prototype (Start Anytime on Eve-40M)
- Implement the 4 core modules (`mesh.py`, `coordinator.py`, `hop_sync.py`, `tools.py`) using Python's built-in standard library (`http.server`, `urllib`, `sqlite3`, `hashlib`, `hmac`, `subprocess`, `json`) plus `safetensors` — zero heavy third-party frameworks.
- Wire `engine_eve_slm.py` directly to `eve_slm` from `C:\Users\fragi\Documents\project-eve` (and include a fast mock engine mode so security and failover tests run in `< 2` seconds on any laptop).
- Pass **Gates 1, 2, 3, and 4** locally by launching 2 to 4 peer processes on localhost ports (`127.0.0.1:8701..8704`).

### Phase 1: Drop In Eve-100M (10B Starter -> 200B Full)
- Load Eve-100M `.safetensors` weights downloaded from `MadCheshire/eve-100m-stage-a-checkpoints`.
- Test real cross-device hops (laptop <-> desktop <-> phone) over local Wi-Fi or Tailscale.
- Run and pass **Gate 5** (`fanout_shards` map-reduce + `fanout_devices` MCP inspection) and **Gate 7** (50-node tree-merge stress test).

### Phase 2: Closed-Loop Discovery Adapters (`iterate_sim`)
- Add domain verifier adapters (`sim_pytest.py`, `sim_sympy.py`, `sim_rdkit.py`, `sim_ngspice.py`, `sim_openscad.py`).
- Run unattended overnight discovery benchmarks and pass **Gate 6** with full Cachalot win/dead-end tracking.

### Phase 3: Standalone `< 5 MB` Compiled Binary (Milestone 6 Edge Release)
- Port the locked, verified `~500`-line protocol from Python to a single static Rust (or Go) binary (`< 5 MB` on disk, `< 15 MB` RAM, `< 0.5%` idle CPU) paired with the native C++/Metal/WebGPU Eve-100M inference engine so Eve hops cleanly onto Windows, macOS, Linux, Raspberry Pi, and mobile devices with zero Python install required.
