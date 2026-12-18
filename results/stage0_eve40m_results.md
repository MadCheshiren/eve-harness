# Stage 0 Verified Results (December 18, 2026)

## 1. Real Live Eve-40M Incremental Swarm Test (Google Colab Free CPU, 0 Units)

Executed with [eve40m_harness_incremental_colab.ipynb](../notebooks/eve40m_harness_incremental_colab.ipynb) using real `eve40m_chat_sft_v2.pt` weights and hot-swappable `~330 KB` `cachalot_extractor` / `cachalot_reader` GQA LoRAs across 12 unseen Cachalot v0.4.0 tasks.

| Metric | `N = 1` (Single Eve-40M) | `N = 5` (5 Real Eve-40M Nodes) |
| --- | :---: | :---: |
| Cachalot Unseen Pass | `4/12` (`33.3%`) | **`6/12` (`50.0%`, `+16.7 pp`)** |
| Secret Refusal (3/3) | `100%` | `100%` |
| Live Peer Health Ping (`GET /h`) | `0 B` | `36 B` |
| File Read/Write + Grant-Once Allowlist + Guardrails | `PASS (local)` | `PASS (93 B tx remote)` |
| Warm `.evepack` Live Hop + Offline Conflict Sync | `-` | `PASS (297 B total tx)` |
| Mid-Flight 50% Worker Kill Failover | `-` | `PASS (2/5 killed -> 3/5 survived)` |
| Avg Wire Traffic Across All Remote Peers | `0 B` | `3,046 B / item` |
| Boot Time (5 Live Models) | `-` | `5.7 s` |
| Total System RAM (All 5 Models + Harness) | `-` | `3.2 / 12.7 GB` |

## 2. Local Phase 0 Verification & Wire Payload Audit (`tests/run_gates_and_payload_bench.py`)

Measured on Windows Python 3.13 (pure Python stdlib, zero third-party dependencies):

- Core harness footprint: `66.1 KB` across 6 files (`wire.py`, `hop_sync.py`, `tools.py`, `fs_tools.py`, `mesh.py`, `coordinator.py`).
- Harness Python heap RAM: `0.45 MB` steady / `2.45 MB` peak (`< 15 MB` budget).
- SHA-256 `safetensors` skill sync over localhost: `14.8 ms` (`< 100 ms` target).
- Wire payload comparison (Verbose JSON vs. `EveWire v1` CBOR + byte-plane `uint16` + adaptive `zlib` + 16-byte prefix caching):
  - `GET /h` (health): `290 B` -> `32 B` (`9.1x` smaller)
  - `POST /t` (Turn 1 with pinned goal): `903 B` -> `185 B` (`4.9x` smaller)
  - `POST /t` (Turn 2 cached prefix): `903 B` -> `78 B` (`11.6x` smaller)
  - `POST /p/o` (warm hop offer): `467 B` -> `126 B` (`3.7x` smaller)
  - `POST /f` (remote signed file write): `106 B`
  - 4,096-token real text/code hop state: `27,075 B` -> `5,667 B` (`4.8x` smaller)
  - 32,768-token real text/code hop state: `216,600 B` -> `16,653 B` (`13.0x` smaller)
- Zero-trust security rejection: `100%` across unsigned/tampered/replayed HTTP requests, `.pt` pickle LoRAs, mismatched base-hash LoRAs, `../../` folder escapes, `policy.json` self-edits, `.env` access, and 9/9 secret-leak payloads.
