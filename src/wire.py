"""Compact EveWire v1 binary codec (pure-stdlib RFC 8949 CBOR + adaptive zlib + uint16 tokens) and HMAC signing."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import struct
import threading
import time
import zlib
from typing import Any

FLAG_ZLIB = 0x01
FLAG_CBOR = 0x02


# ---------------------------------------------------------------------------
# Pure-Stdlib RFC 8949 CBOR Encoder / Decoder (zero third-party dependencies)
# ---------------------------------------------------------------------------
def _cbor_head(major: int, val: int) -> bytes:
    mt = major << 5
    if val < 24:
        return bytes([mt | val])
    if val < 0x100:
        return struct.pack(">BB", mt | 24, val)
    if val < 0x10000:
        return struct.pack(">BH", mt | 25, val)
    if val < 0x100000000:
        return struct.pack(">BI", mt | 26, val)
    return struct.pack(">BQ", mt | 27, val)


def cbor_encode(obj: Any) -> bytes:
    if obj is None:
        return b"\xf6"
    if obj is False:
        return b"\xf4"
    if obj is True:
        return b"\xf5"
    if isinstance(obj, int):
        if obj >= 0:
            return _cbor_head(0, obj)
        return _cbor_head(1, -1 - obj)
    if isinstance(obj, float):
        return b"\xfb" + struct.pack(">d", obj)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        return _cbor_head(2, len(raw)) + raw
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        return _cbor_head(3, len(raw)) + raw
    if isinstance(obj, (list, tuple)):
        return _cbor_head(4, len(obj)) + b"".join(cbor_encode(x) for x in obj)
    if isinstance(obj, dict):
        parts = [_cbor_head(5, len(obj))]
        for k, v in obj.items():
            parts.append(cbor_encode(k))
            parts.append(cbor_encode(v))
        return b"".join(parts)
    raise TypeError(f"Unsupported CBOR type: {type(obj).__name__}")


def _cbor_read_arg(buf: memoryview, pos: int, ai: int) -> tuple[int, int]:
    if ai < 24:
        return ai, pos
    if ai == 24:
        return buf[pos], pos + 1
    if ai == 25:
        return struct.unpack_from(">H", buf, pos)[0], pos + 2
    if ai == 26:
        return struct.unpack_from(">I", buf, pos)[0], pos + 4
    if ai == 27:
        return struct.unpack_from(">Q", buf, pos)[0], pos + 8
    raise ValueError(f"Unsupported CBOR additional info: {ai}")


def _cbor_decode_at(buf: memoryview, pos: int) -> tuple[Any, int]:
    if pos >= len(buf):
        raise ValueError("Truncated CBOR buffer")
    ib = buf[pos]
    pos += 1
    major, ai = ib >> 5, ib & 0x1F
    if major == 0:
        return _cbor_read_arg(buf, pos, ai)
    if major == 1:
        val, pos = _cbor_read_arg(buf, pos, ai)
        return -1 - val, pos
    if major == 2:
        ln, pos = _cbor_read_arg(buf, pos, ai)
        return bytes(buf[pos : pos + ln]), pos + ln
    if major == 3:
        ln, pos = _cbor_read_arg(buf, pos, ai)
        return bytes(buf[pos : pos + ln]).decode("utf-8"), pos + ln
    if major == 4:
        ln, pos = _cbor_read_arg(buf, pos, ai)
        out = []
        for _ in range(ln):
            item, pos = _cbor_decode_at(buf, pos)
            out.append(item)
        return out, pos
    if major == 5:
        ln, pos = _cbor_read_arg(buf, pos, ai)
        out = {}
        for _ in range(ln):
            k, pos = _cbor_decode_at(buf, pos)
            v, pos = _cbor_decode_at(buf, pos)
            out[k] = v
        return out, pos
    if major == 7:
        if ai == 20:
            return False, pos
        if ai == 21:
            return True, pos
        if ai == 22:
            return None, pos
        if ai == 27:
            return struct.unpack_from(">d", buf, pos)[0], pos + 8
    raise ValueError(f"Unsupported CBOR tag major={major} ai={ai}")


def cbor_decode(data: bytes) -> Any:
    val, end = _cbor_decode_at(memoryview(data), 0)
    if end != len(data):
        raise ValueError("Trailing bytes after CBOR payload")
    return val


# ---------------------------------------------------------------------------
# Packed 2-Byte Eve Token IDs (Byte-Plane Split: lo-bytes then hi-bytes)
# Grouping hi-bytes together gives zlib/zstd 2x-4x better compression on 32K vocab!
# ---------------------------------------------------------------------------
def pack_tokens(ids: list[int]) -> bytes:
    n = len(ids)
    lo = bytes(t & 0xFF for t in ids)
    hi = bytes((t >> 8) & 0xFF for t in ids)
    return lo + hi


def unpack_tokens(raw: bytes) -> list[int]:
    if len(raw) % 2 != 0:
        raise ValueError("Packed uint16 token buffer must have even length")
    half = len(raw) // 2
    lo = raw[:half]
    hi = raw[half:]
    return [lo[i] | (hi[i] << 8) for i in range(half)]


# ---------------------------------------------------------------------------
# Adaptive EveWire v1 Framing (1-byte header + optional zlib only if smaller)
# ---------------------------------------------------------------------------
def encode_frame(obj: Any, use_cbor: bool = True) -> bytes:
    if use_cbor:
        raw = cbor_encode(obj)
        flags = FLAG_CBOR
    else:
        raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        flags = 0
    comp = zlib.compress(raw, level=6)
    if len(comp) < len(raw):
        return bytes([flags | FLAG_ZLIB]) + comp
    return bytes([flags]) + raw


def decode_frame(frame: bytes) -> Any:
    if not frame:
        raise ValueError("Empty EveWire frame")
    flags = frame[0]
    body = frame[1:]
    if flags & FLAG_ZLIB:
        body = zlib.decompress(body)
    if flags & FLAG_CBOR:
        return cbor_decode(body)
    return json.loads(body.decode("utf-8"))


# ---------------------------------------------------------------------------
# Signed Wire Authentication (HMAC-SHA256 + 60s Replay Window)
# ---------------------------------------------------------------------------
def sign_headers(peer_id: str, secret: bytes, method: str, path: str, body: bytes) -> dict[str, str]:
    ts = str(int(time.time()))
    nonce = secrets.token_hex(8)  # 16 hex chars (64-bit nonce)
    body_hash = hashlib.sha256(body).hexdigest()
    msg = f"{method.upper()}\n{path}\n{ts}\n{nonce}\n{body_hash}".encode("utf-8")
    sig = hmac.new(secret, msg, hashlib.sha256).hexdigest()
    return {
        "X-P": peer_id,
        "X-T": ts,
        "X-N": nonce,
        "X-S": sig,
    }


class AuthGuard:
    """Validates peer identity, signature, timestamp skew, and nonce replay."""

    def __init__(self, peers_secrets: dict[str, bytes], max_skew_sec: int = 60):
        self.peers_secrets = dict(peers_secrets)
        self.max_skew_sec = max_skew_sec
        self._seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def verify(self, headers: dict[str, str], method: str, path: str, body: bytes) -> tuple[bool, str]:
        # Case-insensitive header lookup
        h = {k.lower(): v for k, v in headers.items()}
        peer = h.get("x-p", "")
        ts_s = h.get("x-t", "")
        nonce = h.get("x-n", "")
        sig = h.get("x-s", "")
        if not (peer and ts_s and nonce and sig):
            return False, "missing_auth_headers"
        secret = self.peers_secrets.get(peer)
        if secret is None:
            return False, "unknown_peer"
        try:
            ts = int(ts_s)
        except ValueError:
            return False, "bad_timestamp"
        now = time.time()
        if abs(now - ts) > self.max_skew_sec:
            return False, "expired_timestamp"

        body_hash = hashlib.sha256(body).hexdigest()
        msg = f"{method.upper()}\n{path}\n{ts_s}\n{nonce}\n{body_hash}".encode("utf-8")
        expected = hmac.new(secret, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return False, "bad_signature"

        key = f"{peer}:{nonce}"
        with self._lock:
            # Prune old nonces
            cutoff = now - (self.max_skew_sec * 2)
            for k in [k for k, t in self._seen.items() if t < cutoff]:
                del self._seen[k]
            if key in self._seen:
                return False, "replayed_nonce"
            self._seen[key] = now
        return True, peer
