# 03. Peer-to-Peer Swarm Mesh and Sync Protocol

## Leaderless by Design

Every device running `eve-harness` is an equal peer on your authorized private network (local Wi-Fi / LAN or private WireGuard / Tailscale). There is no permanent master server and no single point of failure.

- Whichever device receives your prompt wears the temporary coordinator hat for that single task.
- If a battery-powered device (like a phone) receives a large multi-node task and sees an idle, faster peer (like a desktop GPU) in its live peer table, it can forward coordinator duty to that faster peer in one signed `POST /task` call.
- If a worker device sleeps, disconnects, or dies mid-task, the coordinator ignores that timed-out branch and finishes cleanly using the surviving peers.

## Wire Authentication (Signed JSON Over HTTP)

Every request between peers carries four small headers:

- `X-Eve-Peer`: sender's peer ID (must exist in receiver's local `~/.eve-harness/peers.json`).
- `X-Eve-Timestamp`: Unix UTC seconds (rejected if clock skew exceeds `60` seconds to stop replay attacks).
- `X-Eve-Nonce`: random 16-byte hex string (checked against a tiny 2-minute seen-nonce ring buffer).
- `X-Eve-Sig`: base64 Ed25519 signature (or HMAC-SHA256 in early LAN prototypes) over `METHOD + "\n" + PATH + "\n" + TIMESTAMP + "\n" + NONCE + "\n" + SHA256(BODY)`.

Any unsigned message, unknown peer ID, expired timestamp, or bad signature is rejected immediately with `401 Unauthorized` before touching Eve's engine, memory, or tools.

## The Four Mesh Routes

| Route | Purpose | Typical Payload |
| --- | --- | --- |
| `GET /health` | Liveness, hardware tier, base checkpoint `sha256`, cached LoRA hashes, load status, and local MCP capability tags | `~400 bytes` |
| `POST /task` | Execute a task (`single`, `fanout_same`, `fanout_shards`, `fanout_devices`, or `iterate_sim`) | `1–64 KB` |
| `GET /sync` | Fetch Cachalot memory revisions newer than `since_rev` and missing `safetensors` skill fingerprints | `1 KB – 2 MB` |
| `POST /hop/*` | Live `.evepack` session migration (`offer`, `blob/{sha256}`, `commit`) — see [02-hopping-and-evepack.md](02-hopping-and-evepack.md) | `40 KB – 75 MB` |

### Example `GET /health` Response

```json
{
  "peer_id": "desktop-gpu-01",
  "status": "idle",
  "hardware_tier": "desktop_gpu",
  "speed_score": 100,
  "model": {
    "model_id": "eve-100m-v1-armB-2176",
    "base_sha256": "e3b0c442...",
    "max_ctx": 32768
  },
  "loras": {
    "4b21d9f0...": "cachalot_extractor",
    "8d19ac03...": "cachalot_reader",
    "91fe02b4...": "verifier_critic"
  },
  "mcp_scopes": ["fs:read:/projects/eve", "sim:pytest", "sim:rdkit"],
  "cachalot_head_rev": 142
}
```

## Four Built-In Execution Modes

One tiny `POST /task` envelope powers every swarm workflow without adding custom protocols per task:

```json
{
  "task_id": "tsk_01J9Z5A1",
  "mode": "fanout_same",
  "coordinator_peer": "laptop-dev-01",
  "pinned_goal": "Extract the exact endpoint and revision from the provided Cachalot context.",
  "payload": { ... },
  "lora_hint": "cachalot_reader",
  "verifier": "json_schema_check",
  "timeout_sec": 30,
  "max_rounds": 1
}
```

### Mode 1: `fanout_same` (Parallel Voting, Entropy Gate, and Violation-Only Repair)

- Sends the same prompt to `N` awake peers with different random seeds, temperatures, optional PTRM latent jitter, or different LoRA hats (`coder`, `math_tir`, `cachalot_reader`).
- Round 1 runs with strict zero-visibility across peers (no peer sees another peer's draft, avoiding groupthink and the multi-agent Interaction Tax from `arXiv:2608.23541`).
- The coordinator filters candidates through a deterministic checker (schema check, unit test, math evaluator) or runs one batched prefill pass with Eve's `~524 KB` Verifier LoRA (`0.15 ms` swap) to pick the highest-scoring verified answer.
- Optional Round 2 violation-only repair (`repair_on_fail=True`): if every Round-1 candidate fails a deterministic checker that returns a concrete error (such as `missing_keys:['endpoint']`), the harness runs at most 1 repair pass feeding ONLY that short error string — never another peer's prose.
- Entropy-gated local fast path (`escalate_on_entropy`): runs 1 local node first with `0` network bytes and checks Eve's plain output softmax entropy `H(p_3)` (verified at `0.896` AUROC on Eve-40M). Confident answers finish locally immediately; only uncertain spikes wake the peer swarm.

### Mode 2: `fanout_shards` and `fanout_shards_claims` (Map-Reduce + SQLite Contradiction Detector)

- Splits huge inputs (giant server logs, full codebases, or hundreds of research PDFs) into `<= 32K`-token chunks across `N` peers.
- Each peer reads only its local chunk, keeps its scratchpad isolated (`LightWM` subtask box), and emits a compact structured JSON extraction (`~200–500` tokens).
- For fact-heavy corpora with potential contradictions across distant documents, `fanout_shards_claims` (`arXiv:2611.22245`) extracts compact typed claim tuples (`entity_key`, `attribute`, `value`, `unit_or_date`, `source_ref`) into local SQLite and runs a deterministic `< 1 ms` `GROUP BY entity_key, attribute HAVING COUNT(DISTINCT value) > 1` query. The coordinator receives ONLY pre-isolated conflict pairs plus clean facts instead of walls of conflicting prose.
- Consolidation stays strictly bounded:
  - Up to ~30 peers: 1-round fan-out -> single coordinator merge (total merged input stays well under 32K tokens).
  - At 50 to 200+ peers: automatic 2-level tree merge (groups of 8 to 10 worker summaries merge into regional summaries first, then the final coordinator merges the regional summaries so no node ever overflows 32K tokens).

```mermaid
flowchart LR
    Input["Large Corpus (320K - 6.4M+ Tokens)"] --> Split["Coordinator Shards (<= 32K each)"]
    Split --> W1["Peer 1..8 -> JSON"]
    Split --> W2["Peer 9..16 -> JSON"]
    Split --> W3["Peer 17..24 -> JSON"]
    W1 --> M1["Tree Merge A"]
    W2 --> M2["Tree Merge B"]
    W3 --> M3["Tree Merge C"]
    M1 --> Final["Final Coordinator Answer (< 32K)"]
    M2 --> Final
    M3 --> Final
```

### Mode 3: `fanout_devices` (Cross-Device Local MCP Work)

- Dispatches machine-specific subtasks to named peers (for example: ask `laptop-dev` to inspect the frontend repo, ask `desktop-gpu` to scan backend crash logs, and ask `home-nas` to check SQLite backup status).
- Raw files never leave their home machine; only tiny verified summaries travel back over the mesh, and every node enforces its own local folder allowlists.

### Mode 4: `iterate_sim` (Unattended Closed-Loop Discovery + TMAS Dead-End Ledger)

- Runs automated hypothesis-and-test loops for `K` rounds against a real local simulator or verifier (code tests, SymPy/Z3 math bounds, RDKit molecules, ngspice circuits, or OpenSCAD parts).
- Each round follows one strict loop:
  1. Read current best baseline + persistent TMAS `dead_ends` strategy hashes from SQLite (`LightWM` pinned goal).
  2. Fan out `N` parallel proposed tweaks across peers (`fanout_same`).
  3. Skip any repeated dead-end hash immediately before wasting simulator compute, then score new proposals inside the local deterministic simulator (`tools` slot).
  4. Promote any candidate that beats the baseline score; write every failed strategy hash + compact summary (`<= 80` chars) into SQLite `dead_ends` (synced across peers via `GET /s` in `< 1 KB`) so neither later rounds nor other devices repeat broken ideas.
  5. Wipe subtask scratchpads and start round `r + 1`.

## How Swarm Capabilities Compound With Fleet Size

| Fleet Tier | Fleet RAM (`~140 MB`/node on 100M) | Parallel Context & Search | What Unlocks |
| --- | --- | --- | --- |
| Tier 1: Single Device (1 node) | `~140 MB` | 32K ctx; 4–8 parallel rollouts | Offline personal assistant; Best-of-8 voting; sequential `0.15 ms` multi-hat checking |
| Tier 2: Personal Mesh (2–5 nodes) | `~280–700 MB` | 64K–160K ctx; 16–32 tries | Phone + laptop + desktop working as one mind; cross-device MCP queries; fast-chip handoff |
| Tier 3: Team / Lab Mesh (10–30 nodes) | `~1.4–4.2 GB` | 320K–960K ctx; 64–128 tries | Full codebase or paper-folder reading in seconds; high pass-rate test-backed coding/math; 24/7 simulator discovery |
| Tier 4: Edge Fleet (50–200+ nodes) | `~7–28 GB` spread out | 1.6M–6.4M+ ctx; 256+ tries | Privacy-preserving fleet analytics (raw data stays local); 2-level tree consolidation; zero single point of failure |

## Three Hard Swarm Guardrails

1. Deterministic checkers drive real IQ gains: without unit tests, calculators, schema validators, simulators, or grounded documents, 100 copies of a small model can still vote for the same wrong guess on open-ended problems.
2. Keep topology flat (1 to 2 rounds max): never let small models hold 10-round free-form chatroom debates. Fan out in parallel, filter deterministically, and merge cleanly.
3. Private authorized networks only: never auto-scan open networks or auto-propagate to unknown hosts. Every peer is explicitly added by key.

## Conflict-Free Offline Sync (Cachalot + `safetensors` Skills)

Devices go offline constantly (a laptop on a flight, a phone in airplane mode). When two peers reconnect, `GET /sync` reconciles both memory and skills safely:

- Skill cartridges (`safetensors`): deduplicated purely by `sha256`. Sync takes under 100 ms over LAN for a `~524 KB` file. Every received skill passes the base-hash check and optional 5-second local verification gate (FineWeb perplexity drift `< +1.5` and secret-refusal check) before being marked trusted.
- Cachalot SQLite memories: synced by `(scope, subjectKey, revision, content_hash)`.
  - If Peer B has a strictly higher revision descending from Peer A's revision, Peer A fast-forwards cleanly.
  - If Peer A and Peer B both edited the exact same `(scope, subjectKey)` while offline (divergent revisions), NEITHER edit is overwritten. Both versions are preserved and written into Cachalot's `staged_writes` inbox with `status: "conflict"` for explicit review.
  - Small-model automatic memory proposals always enter `staged_writes` (zero direct authority over user-authored `always.*` rules).
