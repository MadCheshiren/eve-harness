# 06. Wire Payload Minimization and External References

## Why Wire Size Matters for Edge Swarms

When Eve runs on phones, laptops, and mini-PCs over home Wi-Fi or mobile data, verbose JSON REST payloads waste both bandwidth and CPU parsing time. Every repeated string key (`"coordinator_peer"`, `"base_sha256"`, `"cachalot_head_rev"`) and every hex-encoded hash (64 ASCII bytes instead of 32 raw bytes) adds dead weight.

## Proven Techniques Borrowed From External Edge-AI and Local-First Systems

1. **Pure Binary CBOR (RFC 8949) With 1-Byte Integer Keys**
   - Inspired by local-first binary sync designs (CBOR over HTTP/WebSockets).
   - Integer keys `0..23` cost **1 single byte** on the wire, and cryptographic digests travel as raw 16-byte or 32-byte binary slices instead of 64-byte hex strings.
   - Implemented in ~90 lines of pure Python standard library (`src/wire.py`) with zero third-party packages.

2. **Packed `uint16` Eve Token-ID Passing With Byte-Plane Splitting**
   - Inspired by edge LLM mesh designs that transmit discrete token IDs instead of UTF-8 text strings, plus Blosc/HDF5 byte-shuffle compression.
   - Because Eve's permanent tokenizer has exactly `32,768` tokens (`0..32767`), every token fits cleanly inside **2 bytes (`uint16`)** rather than 4 bytes (`uint32`) or 4 to 5 bytes of UTF-8 text.
   - Grouping all low bytes first and all high bytes second (`lo_bytes + hi_bytes`) clusters common `0x00` high bytes together so `zlib` crushes token streams significantly tighter than interleaved 16-bit integers.

3. **Adaptive `zlib` Compression (Never Inflates Tiny Packets)**
   - Inspired by `zlib`-framed delta sync protocols.
   - `EveWire v1` prepends a single 1-byte flag header (`bit0 = zlib`, `bit1 = cbor`). It compresses with `zlib` ONLY when the compressed buffer is strictly smaller than the raw CBOR bytes, so tiny 50-byte health pings stay tiny while 4K–32K conversation hops shrink by 70% to 85%.

4. **16-Byte Prefix-Hash Caching (Radix-Style Prompt Deduplication)**
   - Inspired by prefix-cache-aware LLM routing.
   - On Turn 1, the coordinator sends the pinned Cachalot goal prefix once. Each worker caches it under its 16-byte SHA-256 prefix hash. On Turn 2+, the coordinator sends ONLY the 16-byte hash (falling back cleanly on a `409 prefix_miss` if a peer restarted).

5. **Content-Addressed SQLite WAL Delta Sync (CAS)**
   - Inspired by Git/IPFS content-addressing and local-first SQLite WAL mutation outboxes.
   - Blobs (base weights, `.safetensors` skill cartridges, hop deltas) are addressed strictly by SHA-256 so cached blobs take **0 bytes** on warm hops.
   - Memory sync exports positional tuples (`[scope, key, rev, parent_hash, hash, body, actor]`) rather than repeated JSON dictionaries.

6. **Future Phase 3 Transport Reference (Native Rust/Go Binary)**
   - When porting the verified `~500`-line protocol from Python to a `< 5 MB` compiled binary in Milestone 6, **Iroh** or **libp2p over QUIC/UDP** plus **FlatBuffers** zero-copy framing are the top references for intermittent Wi-Fi-to-5G handoffs and NAT hole punching without a central server.

## `EveWire v1` Byte Layout

```text
Byte 0       : Flags (bit 0 = zlib compressed, bit 1 = CBOR binary; 0 = minified JSON)
Bytes 1..N   : Payload bytes
Auth Headers : X-P (peer_id), X-T (unix_sec), X-N (16-hex nonce), X-S (HMAC-SHA256 hex)
```

Short route paths keep HTTP headers minimal too: `/h` (health), `/t` (task), `/s` (sync), `/b/<sha>` (blob fetch), `/p/o` (hop offer), `/p/b/<sha>` (hop blob put), `/p/c` (hop commit).
