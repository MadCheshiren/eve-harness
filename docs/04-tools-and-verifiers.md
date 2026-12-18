# 04. Pluggable Tool, Verifier, Simulator, and Security Spec

## Why One Tiny Adapter Interface Powers Everything

Eve-100M is at her best when she acts as the fast reasoning brain and lets deterministic local tools do exact checking, arithmetic, simulation, and file reading. Instead of writing heavy framework plugins for every domain, `eve-harness` uses one universal subprocess adapter contract.

Any executable or script that reads one JSON line from `stdin` and writes one JSON line to `stdout` works out of the box across every execution mode (`fanout_same`, `fanout_devices`, and `iterate_sim`).

## The Universal Adapter Contract

### Input (`stdin` JSON from `eve-harness`)

```json
{
  "task_id": "tsk_01J9Z5A1",
  "adapter": "sim:rdkit",
  "mode": "score_candidate",
  "candidate": "CC(=O)Oc1ccccc1C(=O)O",
  "baseline_score": 0.62,
  "params": {
    "target_qed_min": 0.70,
    "max_mw": 400
  },
  "sandbox": {
    "allowed_roots": ["C:/Users/fragi/Documents/eve-experiments"],
    "read_only": true,
    "network_allowed": false
  },
  "timeout_sec": 15
}
```

### Output (`stdout` JSON back to `eve-harness`)

```json
{
  "pass": true,
  "score": 0.74,
  "feedback": "Valid SMILES; QED=0.74 (+0.12 over baseline), MW=180.16, 0 Lipinski violations.",
  "metrics": {
    "qed": 0.74,
    "mw": 180.16,
    "logp": 1.31
  },
  "artifacts": [],
  "elapsed_ms": 18
}
```

### Harness Enforcement Rules on Every Adapter Call

- Hard wall-clock timeout: if an adapter does not return valid JSON within `timeout_sec`, the harness kills the entire child process tree and marks the candidate `{ "pass": false, "score": -1e9, "feedback": "timeout" }`.
- Output size cap: `stdout` and `stderr` are capped (default `64 KB`) so a noisy compiler or simulator log can never blow out RAM or overflow Eve's context window.
- Never trust model-supplied paths: the harness resolves canonical absolute paths (`realpath`) and rejects any path escaping `allowed_roots` BEFORE spawning the tool.

## Ready-to-Plug Adapter Catalog (Code and Non-Code Discovery)

Because the interface is identical across domains, you can swap the checker binary without changing a single line of Eve or `eve-harness`:

| Domain | Adapter Name | Local Tool Behind It | What `iterate_sim` / `fanout_same` Can Discover or Verify |
| --- | --- | --- | --- |
| Software & SQL | `sim:pytest`, `sim:tsc`, `sim:sqlite` | `pytest`, TypeScript compiler, local SQLite | Multi-hypothesis bug fixes, unit-test-backed patches, query plans, strict schema checks |
| Math & Logic | `sim:sympy`, `sim:z3`, `tool:calc` | SymPy, Z3 SMT solver, exact Python eval | Inline exact arithmetic inside `<think>`, algebraic identity checks, tighter inequality bounds, constraint proofs |
| Chemistry & Drugs | `sim:rdkit`, `sim:vina` | RDKit, AutoDock Vina | Proposing local SMILES edits to improve solubility, QED, binding energy, or rule-of-five constraints |
| Materials & Physics | `sim:ase`, `sim:pymatgen` | Atomic Simulation Environment, pymatgen | Screening crystal/composition variants against fast surrogate energy and stability filters |
| Circuits & 3D CAD | `sim:ngspice`, `sim:openscad` | ngspice, OpenSCAD / CadQuery | Tuning resistor/capacitor filter values for target gain/noise, or tweaking parametric 3D mechanical brackets against weight/clearance checks |
| Literature Mining | `tool:doc_extract` | Local PDF/Markdown chunker + JSON schema validator | Cross-paper hypothesis mining across hundreds of local papers (finding conflicting claims or untested pairs across fields) |
| Local Machine MCP | `mcp:fs_read`, `mcp:git_status` | Local read-only Filesystem & Git adapters | Checking files, logs, configs, and Cachalot `STALE:` anchors across your own devices |
| Neural Critic Fallback | `lora:verifier_critic` | Eve's own `~524 KB` Verifier GQA LoRA | Fast single-prefill scoring when no deterministic simulator exists (e.g., open-ended prose or summarization) |

## Zero-Trust Security Architecture

Even on a personal home network, small models can be tricked by untrusted text inside web pages, PDFs, or cloned git repos (prompt injection). The harness treats every model output and every incoming network packet as untrusted until verified by deterministic code:

### 1. Network and Peer Trust
- Binds strictly to private interfaces (LAN or WireGuard/Tailscale IP; never exposed to the public internet without explicit tunneling).
- Every incoming peer request must pass Ed25519/HMAC signature verification against `~/.eve-harness/peers.json` and the 60-second replay window.

### 2. Safe Skill Cartridges Only (`safetensors`)
- LoRA files are accepted ONLY in `.safetensors` format.
- Any `.pt`, `.pth`, `.bin`, or `.pkl` file is rejected outright before reading to eliminate Python pickle code-execution risks.
- Every skill must carry a matching `base_sha256` pointing to the currently loaded Eve trunk.

### 3. Local File Policy (`policy.json`) With Persistent Write Allowlist
- Every device keeps its own `~/.eve-harness/policy.json` containing `read_roots` (folders Eve can browse via `fs_list` and read via `fs_read`) and `write_allow` (specific files or folders where Eve can write freely without asking again).
- Zero-nag workflow ("grant once, allow always"):
  - Any file or folder inside `write_allow` allows immediate atomic `fs_write` / targeted `patch_target` edits (with automatic `.bak` backup and a 256 KB cap) so Eve never interrupts you while you are working on something else.
  - Any file inside `read_roots` that is NOT yet in `write_allow` lands safely in `staged_edits` with a compact unified diff preview. Approving it with `remember="file"` or `remember="folder"` writes the change AND permanently adds that file or folder to `write_allow` so future edits proceed automatically.
- Unbreakable guardrails (enforced EVEN inside `write_allow`):
  - All paths are canonicalized and checked against allowed roots — any `../` traversal or symlink escape is blocked deterministically.
  - Sensitive files and directories (`.env`, `.ssh`, `.aws`, `.git`, `.pem`, `.key`, `.pt`/`.pkl`, and `policy.json` / `peers.json` themselves) can NEVER be read or modified by Eve — preventing Eve from ever editing her own permission file.
  - Every write passes the deterministic secret blocker before touching disk.
  - Remote peers (`POST /f` via `fanout_devices`) are always governed strictly by the target device's own local `policy.json`.

### 4. Cachalot Memory Protection
- Small-model memory writes (`mem_propose`) never overwrite active user preferences (`actor: "user"`, `always.*`) and always land in Cachalot's `staged_writes` review inbox with zero authority until approved.
- Every outgoing message and every proposed memory note passes Cachalot's secret-pattern blocker (rejecting API keys, `hf_...` tokens, private keys, JWTs, and passwords before they can be stored or synced across the mesh).
