# 02. Live Hopping and the `.evepack` Capsule

## What Device Hopping Means for Eve

Most AI assistants are trapped on one giant server or stuck as a multi-gigabyte download on one laptop. Because Eve-100M's entire body and mind fit in under 100 MB (about 55 MB for compressed base weights, ~1.5 MB for specialist skills, ~1 to 2 MB for Cachalot SQLite memory, and ~12 to 20 MB for a typical active conversation), Eve can genuinely bring herself from one authorized device to another in 1 to 3 seconds over local Wi-Fi.

Even better: hopping is content-addressed.

- Cold hop (first time visiting a new device): Eve automatically brings her full self — base weights, active skill cartridges, Cachalot memory delta, and active conversation state (~70 to 90 MB total; ~1 to 3 seconds on Wi-Fi 6).
- Warm hop (returning to a device she visited before): the receiving device already has the exact base weights and LoRAs cached by SHA-256 fingerprint, so only the fresh Cachalot memory updates and live conversation state cross the wire (~40 KB to 5 MB; under 100 milliseconds).

## Footprint Comparison Across Eve Tiers

| Capsule Piece | Eve-40M (Q4) | Eve-100M (Q4) | Eve-400M (Q4) |
| --- | --- | --- | --- |
| Base weights (cached by SHA-256) | `~28 MB` | `~55.6 MB` | `~230–250 MB` |
| Active GQA LoRA cartridges (3 skills) | `~1.0 MB` | `~1.5 MB` | `~4.0 MB` |
| Cachalot SQLite memory / WAL delta | `~0.1–2 MB` | `~0.1–2 MB` | `~0.1–2 MB` |
| Live state (text replay, `zstd`, up to 32K) | `~5–40 KB` | `~5–40 KB` | `~5–40 KB` |
| Live state (raw KDA + Q8 KV, 4K / 32K) | `~6 MB` / `N/A` | `~12 MB` / `~71 MB` | `~25 MB` / `~140 MB` |
| Typical warm hop (weights cached) | `< 1 MB` | `< 2 MB` | `< 2 MB` |
| Typical cold hop (brand-new device) | `~31 MB` | `~60–75 MB` | `~240–260 MB` |

## Adaptive State Transfer: Raw Tensors vs. Text Replay

Never blindly ship a 70 MB raw KV+KDA tensor blob over a slow connection, and never force a weak phone CPU to re-read 32,000 tokens from scratch over fast home Wi-Fi. The harness picks the optimal transfer mode automatically during the hop handshake:

| Condition | Chosen Mode | Why |
| --- | --- | --- |
| Fast link (`>= 80 Mbps` LAN/Wi-Fi) AND target is weak CPU (e.g., Desktop -> Phone) AND backends match numerically | `raw_state` | Sending `12–71 MB` takes 1 to 2 seconds, avoiding a 30 to 60 second CPU prefill stall on the phone |
| Slow link (4G/5G / remote Tailscale) OR target is fast GPU/CPU (e.g., Phone -> Desktop) | `text_replay` | 32K tokens compressed with `zstd` is only `~40 KB`, and a desktop GPU re-prefills it in under 0.5 seconds |
| Cross-vendor hardware mismatch (e.g., Apple Metal FP16 -> CUDA BF16 -> x86 AVX2) | `text_replay` | Avoids subtle floating-point drift inside KDA's recurrent state matrices across different chip kernels |

## The `.evepack` Manifest Format

An `.evepack` is a signed JSON manifest pointing to immutable SHA-256 blobs. Blobs are never re-sent if the receiving device already has that SHA-256 hash in its local cache directory (`~/.eve-harness/blobs/`).

```json
{
  "format": "evepack/v1",
  "hop_id": "hop_01J9Z4K8M2Q7",
  "created_utc": "2026-12-18T10:15:00Z",
  "source_peer_id": "desktop-gpu-01",
  "target_peer_id": "laptop-dev-01",
  "model": {
    "model_id": "eve-100m-v1-armB-2176",
    "base_sha256": "e3b0c442...",
    "quant": "q4_0",
    "size_bytes": 58300800,
    "tokenizer_sha256": "9a7f11c0..."
  },
  "active_loras": [
    {
      "name": "cachalot_extractor",
      "format": "safetensors",
      "sha256": "4b21d9f0...",
      "size_bytes": 536576,
      "mounted": true
    }
  ],
  "memory": {
    "cachalot_schema_version": 4,
    "sync_mode": "delta_log",
    "delta_sha256": "7c90aa12...",
    "size_bytes": 48200
  },
  "session": {
    "session_id": "sess_main_01",
    "transfer_mode": "text_replay",
    "pinned_goal_prefix_hash": "11ab34cd...",
    "state_sha256": "88ff210e...",
    "token_count": 3840,
    "backend_tag": "pytorch-cpu-fp32"
  },
  "signature": {
    "alg": "ed25519",
    "key_id": "peer:desktop-gpu-01",
    "sig_b64": "..."
  }
}
```

## Atomic Handoff Sequence (No Split-Brain Eve)

A hop follows a clean 4-step handshake so an active conversation is never duplicated or half-transferred if Wi-Fi blinks mid-hop:

```mermaid
sequenceDiagram
    participant Src as "Source Device (Desktop)"
    participant Dst as "Target Device (Laptop)"

    Src->>Src: Pause local session turn and build signed .evepack manifest
    Src->>Dst: POST /hop/offer (signed manifest, ~1 KB)
    Dst->>Dst: Verify signature, trust list, safetensors-only LoRAs, and check local blob cache
    Dst-->>Src: 200 OK { needed_hashes: [delta_sha, state_sha], chosen_mode: "text_replay" }
    loop Only missing blobs
        Src->>Dst: PUT /hop/blob/{sha256} (streamed bytes)
        Dst->>Dst: Verify SHA-256 digest before accepting into cache
    end
    Src->>Dst: POST /hop/commit { hop_id }
    Dst->>Dst: Merge Cachalot delta, mount LoRA, restore session state
    Dst-->>Src: 200 OK { status: "active_on_target" }
    Src->>Src: Mark local session as "handed_off" (read-only archive)
```

If any step fails before `POST /hop/commit` succeeds, the target drops temporary state and the source device stays active with zero data loss.

## The Local Runtime Reality (Weights Cannot Run Themselves)

Even when Eve brings her full ~56 MB base weights to a new device, something on that device has to execute them and talk to local tools:

- On computers you own (laptop, desktop, home server, Raspberry Pi): install the tiny `eve-harness` host daemon once (~3 to 5 MB compiled binary, or Python script in Phase 0). Because it runs natively on the OS, it can safely expose authorized local Filesystem/Git MCPs inside strict folder allowlists.
- In a browser tab (zero local install): a future WebGPU/WASM build of Eve can receive an `.evepack` right inside a browser for chat and Cachalot reading, while respecting browser sandboxes (browser tabs cannot inspect arbitrary laptop folders unless they connect to a local `eve-harness` daemon running on `127.0.0.1`).

## Security Invariants for Hopping

- Authorized peers only: `POST /hop/offer` rejects any source peer whose Ed25519 public key (or shared mesh HMAC key) is not in the target device's local `~/.eve-harness/peers.json`. Eve can never hop to an unauthorized machine.
- Hash-pinned skills only: every LoRA listed in `active_loras` must declare `format: "safetensors"`, pass SHA-256 verification, and match `model.base_sha256`. Any `.pt`, `.bin`, or `.pkl` pickle file is rejected immediately.
- Local sandbox stays local: when Eve hops from your desktop to your laptop, she inherits the laptop's local MCP folder allowlist — a hop manifest can NEVER grant itself new filesystem permissions on the target machine.
