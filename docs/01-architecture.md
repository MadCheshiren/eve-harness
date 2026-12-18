# 01. Architecture Blueprint

## Why Eve Needs Her Own Tiny Harness

Standard agent frameworks assume a cloud API or a multi-gigabyte local server, so they burn hundreds of megabytes of RAM on middleware, message brokers, and bloated plugin layers. If the harness weighs more than Eve herself (`~55 MB` Q4 weights, `~140 MB` RAM at 32K context), it ruins the whole point of building an ultra-compact model.

`eve-harness` is designed as one small local peer daemon that sits directly beside Eve's inference runner, her `0.15 ms` GQA LoRA switcher, and her local Cachalot SQLite database.

```mermaid
flowchart TD
    User["User / CLI / Phone / Browser UI"] --> Coord["Leaderless Task Coordinator"]
    Coord --> WM["LightWM Working Memory"]
    WM --> Prefix["Pinned Global Goal (Cachalot Prefix)"]
    WM --> Scratch["Disposable Subtask Scratchpad (Cleared Per Step)"]

    Coord --> Engine["Local Eve Engine (40M / 100M / 400M)"]
    Engine --> LoRA["0.15 ms GQA LoRA Switcher (safetensors only)"]
    Coord --> Tools["Pluggable Verifier / Simulator / MCP Slot"]
    Coord --> Cachalot["Cachalot SQLite Memory (staged_writes + secret guard)"]

    Coord <--> Bus["Signed Peer Mesh Bus (LAN / Tailscale)"]
    Bus <--> PeerA["Peer Node A (Laptop)"]
    Bus <--> PeerB["Peer Node B (Desktop GPU)"]
    Bus <--> PeerC["Peer Node C (Mini-PC / Phone)"]

    Bus <--> Hop["Adaptive .evepack Handoff"]
```

## Hard Resource Budgets

Every design choice in this folder must stay strictly inside these ceilings:

| Resource | Hard Ceiling | Notes |
| --- | --- | --- |
| Core daemon size | `< 5 MB` compiled binary | Phase 0 starts as ~300 to 600 lines of zero-dependency Python; Phase 2 compiles to Rust or Go |
| Extra harness RAM per node | `< 15 MB` | Sits on top of Eve's `~70 MB` (40M) or `~140 MB` (100M 32K) active footprint |
| Idle CPU usage | `< 0.5%` | Event-driven HTTP/WebSocket listener; lightweight health pings only |
| External services required | `0` | No Docker, Redis, Kafka, Postgres, or cloud coordinator |
| Network requirement | Private mesh only | Local Wi-Fi (LAN) or private WireGuard / Tailscale overlay |

## The Four Core Modules

The harness is split into exactly four small modules so each one can be read, tested, and replaced independently:

### 1. Peer Mesh Bus (`mesh`)

A tiny signed HTTP/JSON-RPC (or WebSocket) daemon running on each authorized device. It exposes four routes (`GET /health`, `POST /task`, `GET /sync`, `POST /hop`), verifies cryptographic signatures on every incoming message, and tracks a live peer table containing:

- Peer ID and display name (for example, `phone-main`, `laptop-dev`, `desktop-gpu`).
- Hardware tier and speed score (`phone_cpu`, `laptop_cpu`, `desktop_gpu`) so heavy work can be routed to fast chips.
- Exact SHA-256 hash of the loaded Eve base checkpoint (prevents mismatched skill files or raw state tensors from ever colliding).
- List of cached `safetensors` LoRA fingerprints (`sha256 -> skill_name`).
- Current load (`idle`, `busy`, active slots) and allowed local MCP capabilities (for example, `["fs:read:/projects/web", "sim:pytest"]`).

### 2. Leaderless Per-Task Coordinator and `LightWM` Working Memory (`coordinator`)

No device is permanently "the boss." Whichever device receives your prompt becomes the temporary coordinator for that turn:

- If a weak device (like a phone on battery) receives a heavy multi-node prompt and a fast desktop is awake on the mesh, it can forward coordinator duty to the desktop in one signed message.
- For multi-step tasks, the coordinator enforces a two-box working memory split (adapted from LightWM):
  - Global Task Box: pinned from Cachalot (`memory_compile_prefix`), holding the user's goal, constraints, and already-verified facts. Never polluted by raw tool dumps.
  - Subtask Scratchpad Box: holds only the active step's context (one file chunk, one error log, or one simulator run) and gets wiped clean as soon as the verified result is extracted.
- To prevent small-model drift, multi-node workflows stay flat: 1-round fan-out -> deterministic filter -> single merge (or a 2-level tree merge when running 50+ nodes so the coordinator's 32K context window never overflows).

### 3. Pluggable Verifier, Simulator, and MCP Adapter Slot (`tools`)

Every external tool — whether it is a code test runner, a math solver, a chemistry simulator, a local folder MCP, or Eve's own `~524 KB` Critic LoRA — talks to the harness through one dead-simple subprocess contract:

- Input on `stdin`: one JSON object describing the task, candidate output, and allowed sandbox scope.
- Output on `stdout`: one JSON object `{ "pass": bool, "score": float, "feedback": str, "artifacts": [...] }`.
- Hard wall-clock timeout and strict per-device permission sandbox enforced by the harness, never trusted to the model.

### 4. Conflict-Free Sync and Adaptive `.evepack` Handoff (`sync` + `hop`)

Handles both background peer synchronization and active session migration:

- Skill files (`safetensors`) sync by SHA-256 fingerprint — if a peer already has a `~524 KB` cartridge cached, zero bytes are transferred.
- Cachalot SQLite memories and `staged_writes` sync by `(scope, subjectKey, revision)`. If two offline devices edit the same memory key independently, both versions are kept and explicitly marked as a conflict — never silently overwritten.
- Active conversation hopping automatically chooses between transferring raw KDA+KV state tensors (best over fast Wi-Fi to a weaker device) or transferring a compressed `zstd` text transcript plus Cachalot delta and re-prefilling on arrival (best over slow mobile links or across different GPU/CPU vendors).

## Engine Adapter Boundary (Swappable Model Backend)

The harness never hardcodes PyTorch, JAX, or llama.cpp internals. It calls a tiny 5-method `EveEngine` interface:

```text
EveEngine:
  info() -> { model_id, base_sha256, max_ctx, active_lora, device_tier }
  swap_lora(lora_path_or_none) -> latency_ms
  generate(prompt, max_tokens, temperature, seed, n_samples, grammar?) -> [candidates]
  score_candidates(prompt, candidates, verifier_lora_path) -> [scores]
  export_live_state() / import_live_state(state_bytes)   # optional for raw-tensor hops
```

This keeps the harness 100% compatible with:

- Stage 0 (today): `eve_slm` pure-PyTorch CPU/CUDA engine running Eve-40M (`C:\Users\fragi\Documents\project-eve`).
- Stage 1 (next): `eve_slm` running Eve-100M checkpoints exported as `.safetensors` from Kaggle/TRC.
- Stage 2 (later): native C++/Rust/Metal or WebGPU edge runtime (`~3–5 MB`) with zero changes to the mesh protocol, `.evepack` format, or tool adapters.

## How Capability Scales by Underlying Model Tier

The exact same harness unlocks progressively stronger behaviors as you plug in stronger Eve checkpoints:

| Eve Tier | Disk / 32K RAM | Best Swarm Use Cases | Real Ceiling |
| --- | --- | --- | --- |
| Eve-40M (1B, live now) | `~28 MB` / `~70 MB` | Zero-cost harness testing; parallel Cachalot note sorting, secret screening, short-text voting (`<=512` tok) | 512-token limit; cannot write valid code or scientific tweaks |
| Eve-100M Starter (10B) | `~55 MB` / `~140 MB` | Parallel log and folder scanning (`4K–8K`/node); cross-device MCP checks; unseen JSON extraction; small scripts | Too thin on multi-step logic for hard debugging or simulator discovery |
| Eve-100M Full (200B + OPKD) | `~55 MB` / `~140 MB` | Portable sweet spot: 320K–6M+ token map-reduce; high pass-rate test-backed code/SQL/math; 24/7 local tweaks in simulators | Favors local incremental tweaks over bold multi-part redesigns |
| Eve-400M (200B + OPKD) | `~230–250 MB` / `~340 MB` | Serious research-team swarm: 5x–10x higher hit rate per try; sharp coordinator connecting subtle dots across hundreds of papers | Heavier footprint; best suited for laptops, desktops, and lab servers |
