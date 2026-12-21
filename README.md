# Eve Harness (`eve-harness`)

An ultra-lightweight local runner, migration shell, and peer-to-peer swarm harness built specifically for Project Eve (`Eve-40M`, `Eve-100M`, and `Eve-400M`).

## What This Harness Does (In Plain Words)

Eve's neural network is intentionally tiny (about 55 MB compressed for Eve-100M). Instead of trying to cram the whole internet or a giant cloud stack inside one model, Eve stays fast and portable by carrying four small pieces around with her:

1. Her frozen base brain (the base model weights).
2. Tiny swappable skill files (`~524 KB` safe raw-weight LoRAs that swap in 0.15 milliseconds).
3. Her long-term memory database (Cachalot SQLite).
4. This lightweight harness (`eve-harness`), which lets her talk to local tools, hop smoothly from one device to another, and team up with other copies of herself on your private network.

## Core Design Rules

- Tiny footprint: target 300 to 600 lines for the core daemon, under 5 MB compiled binary (or zero-dependency Python prototype first), under 15 MB extra RAM per device, and under 0.5% idle CPU.
- Zero heavy infrastructure: no Docker, no Redis, no Kafka, no Kubernetes, and no central cloud server required.
- Model-tier agnostic: the exact same harness plugs into Eve-40M today for zero-cost testing, and drops straight onto Eve-100M (10B or 200B) and Eve-400M once their weights finish training.
- Leaderless by design: every device is an equal peer. Whichever device receives your message leads that task (or hands heavy work to your fastest awake computer).
- Strictly authorized and zero-trust: runs only on your private Wi-Fi or Tailscale/WireGuard network with signed messages, `safetensors`-only skill files, per-device folder allowlists, and Cachalot's review inbox and secret blocker.

## Documentation Map

Read the specs in order before writing implementation code:

1. [01-architecture.md](docs/01-architecture.md) — The four core modules, memory layout (`LightWM` two-box split), hardware footprint budgets, and how the harness wraps Eve's engine.
2. [02-hopping-and-evepack.md](docs/02-hopping-and-evepack.md) — How Eve packs her active mind, memory, skills, and (when needed) base weights into an `.evepack` capsule to hop across devices in 1 to 3 seconds.
3. [03-swarm-and-protocol.md](docs/03-swarm-and-protocol.md) — The tiny peer-to-peer HTTP/JSON-RPC mesh bus, leaderless task routing, four built-in teamwork modes, 2-level tree merging for 50+ nodes, and conflict-free offline sync.
4. [04-tools-and-verifiers.md](docs/04-tools-and-verifiers.md) — The uniform stdin/stdout JSON slot that connects Eve to code tests, math checkers, chemistry/circuit/CAD simulators, local file MCPs, and her own Critic LoRA, plus the security rules.
5. [05-testing-and-roadmap.md](docs/05-testing-and-roadmap.md) — The mandatory 7-gate test suite (Gates 1 to 4 buildable right now on Eve-40M) and the phased build plan from Python prototype to compiled Rust/Go binary.
6. [06-wire-optimization-and-references.md](docs/06-wire-optimization-and-references.md) — External edge-AI and local-first protocol references plus the `EveWire v1` binary format (`CBOR + uint16 tokens + adaptive zlib + 16-byte prefix caching`).

## Verified Stage 0 Benchmarks

Full details live in [results/stage0_eve40m_results.md](results/stage0_eve40m_results.md).

- Pure built-in Python core (`86.6 KB`, `0.51 MB` steady / `2.99 MB` peak RAM, zero external dependencies).
- Tested live across 5 real Eve-40M nodes on free Colab CPU (`0` compute units): Cachalot unseen accuracy jumped from `4/12` (`33.3%`) on 1 node to `6/12` (`50.0%`, `+16.7 pp`) on 5 nodes with `100%` secret refusal, `36 B` health pings, `93 B` remote allowlisted file writes, `297 B` warm `.evepack` live hops with conflict-free sync, and clean survival after killing 2/5 live nodes mid-flight.
- Dec 2026 Audit Upgrades verified locally in `tests/run_gates_and_payload_bench.py`:
  - Typed Claim-Pair SQLite Contradiction Detector (`fanout_shards_claims`): caught 2/2 buried conflicts across 20 shards in `0.65 ms` SQLite with `837 B` final merge brief and 100% secret blocking.
  - Plain Output Entropy `H(p_3)` Swarm Escalation Gate (`escalate_on_entropy`): `0 B` wire traffic on confident local answers (`H <= 0.45`), automatic 3-peer swarm escalation on uncertain prompts (`148 B` tx), plus optional verified `LoopCD-Logit (w=0.6)` decoding in `EveSLMEngine`.
  - TMAS Dead-End Strategy Table + Interaction Tax Violation-Only Repair (`iterate_sim` / `fanout_same`): 1-round verifier-error-only repair (zero peer prose shared), automatic skipping of repeated dead-ends before simulator calls, and `88 B` (`< 1 KB`) cross-peer dead-end sync over `GET /s`.

## Run Local Verification Suite

```sh
python tests/run_gates_and_payload_bench.py
```

## Related Repositories

- Model code, tokenizer, and Eve-40M weights: `C:\Users\fragi\Documents\project-eve` (`https://github.com/MadCheshiren/project-eve`)
- Eve-100M Stage A cloud checkpoints: private Hugging Face repo `MadCheshire/eve-100m-stage-a-checkpoints`
