"""Ultra-lightweight signed HTTP peer daemon and EveWire client (pure Python stdlib)."""

from __future__ import annotations

import hashlib
import http.server
import socketserver
import threading
import urllib.error
import urllib.request
from typing import Any, Callable

from .hop_sync import BlobStore, LocalMemoryStore, sha256_bytes, sha256_hex
from .wire import AuthGuard, decode_frame, encode_frame, sign_headers, unpack_tokens


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class EveWireClient:
    """Minimal HTTP client sending/receiving compact EveWire frames with byte telemetry."""

    def __init__(self, peer_id: str, secret: bytes):
        self.peer_id = peer_id
        self.secret = secret
        self.tx_bytes = 0
        self.rx_bytes = 0

    def request(
        self,
        base_url: str,
        method: str,
        path: str,
        obj: Any = None,
        raw_body: bytes | None = None,
        timeout: float = 10.0,
        unsigned: bool = False,
        custom_headers: dict[str, str] | None = None,
    ) -> tuple[int, Any, int, int]:
        if raw_body is not None:
            body = raw_body
        elif obj is not None:
            body = encode_frame(obj, use_cbor=True)
        else:
            body = b""

        headers = {"Content-Type": "application/octet-stream"}
        if not unsigned:
            headers.update(sign_headers(self.peer_id, self.secret, method, path, body))
        if custom_headers:
            headers.update(custom_headers)

        req = urllib.request.Request(f"{base_url.rstrip('/')}{path}", data=(body if method != "GET" else None), headers=headers, method=method)
        self.tx_bytes += len(body)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                rx = resp.read()
                self.rx_bytes += len(rx)
                data = decode_frame(rx) if rx and resp.headers.get("X-Raw") != "1" else rx
                return resp.status, data, len(body), len(rx)
        except urllib.error.HTTPError as e:
            rx = e.read()
            self.rx_bytes += len(rx)
            try:
                data = decode_frame(rx) if rx else {"err": e.code}
            except Exception:
                data = {"err": e.code}
            return e.code, data, len(body), len(rx)


class EvePeerNode:
    """Single ultra-lightweight peer daemon exposing /h, /t, /s, /b/<sha>, and /p/*."""

    def __init__(
        self,
        peer_id: str,
        host: str,
        port: int,
        peers_secrets: dict[str, bytes],
        memory: LocalMemoryStore,
        blobs: BlobStore,
        engine: Any,
        speed_score: int = 50,
        hardware_tier: str = "laptop_cpu",
        mcp_scopes: list[str] | None = None,
        task_handler: Callable[[dict[int, Any]], dict[int, Any]] | None = None,
        file_policy: Any = None,
    ):
        self.peer_id = peer_id
        self.host = host
        self.port = port
        self.auth = AuthGuard(peers_secrets)
        self.memory = memory
        self.blobs = blobs
        self.engine = engine
        self.speed_score = speed_score
        self.hardware_tier = hardware_tier
        self.mcp_scopes = mcp_scopes or []
        self.task_handler = task_handler
        self.file_policy = file_policy

        self.prefix_cache: dict[bytes, bytes] = {}  # 16-byte prefix hash -> packed prefix bytes
        self.pending_hops: dict[str, dict[int, Any]] = {}
        self.active_sessions: dict[str, list[int]] = {}
        self._server: _ThreadedHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def compact_health(self) -> dict[int, Any]:
        """Ultra-compact integer-keyed health payload (< 90 bytes in CBOR!).

        0: peer_id, 1: speed_score, 2: tier_code (0=phone,1=laptop,2=gpu),
        3: base_sha256[:16], 4: lora_hashes_16B, 5: cachalot_head_rev
        """
        tier_map = {"phone_cpu": 0, "laptop_cpu": 1, "desktop_gpu": 2}
        info = self.engine.info()
        base_b = bytes.fromhex(info["base_sha256"])[:16]
        lora_b = [bytes.fromhex(h)[:16] for h in self.blobs.list_loras().keys()]
        return {
            0: self.peer_id,
            1: self.speed_score,
            2: tier_map.get(self.hardware_tier, 1),
            3: base_b,
            4: lora_b,
            5: self.memory.head_revision(),
        }

    def start(self):
        node = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return  # Silent by default

            def _send_frame(self, code: int, obj: Any):
                raw = encode_frame(obj, use_cbor=True)
                self.send_response(code)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def _send_raw(self, code: int, raw: bytes):
                self.send_response(code)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Raw", "1")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def _read_and_auth(self, method: str) -> tuple[bool, bytes]:
                clen = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(clen) if clen > 0 else b""
                ok, reason = node.auth.verify(dict(self.headers.items()), method, self.path, body)
                if not ok:
                    self._send_frame(401, {0: reason})
                    return False, b""
                return True, body

            def do_GET(self):
                ok, _ = self._read_and_auth("GET")
                if not ok:
                    return
                if self.path == "/h":
                    self._send_frame(200, node.compact_health())
                elif self.path.startswith("/s"):
                    # /s?r=<since_rev>
                    since = 0
                    if "r=" in self.path:
                        try:
                            since = int(self.path.split("r=", 1)[1].split("&", 1)[0])
                        except ValueError:
                            since = 0
                    loras_out = [[name, bytes.fromhex(h)] for h, name in node.blobs.list_loras().items()]
                    sync_payload: dict[int, Any] = {0: node.memory.export_compact_delta(since), 1: loras_out}
                    de_rows = node.memory.export_dead_ends_delta()
                    if de_rows:
                        sync_payload[2] = de_rows
                    self._send_frame(200, sync_payload)
                elif self.path.startswith("/b/"):
                    digest = self.path[3:]
                    try:
                        self._send_raw(200, node.blobs.get_blob(digest))
                    except FileNotFoundError:
                        self._send_frame(404, {0: "blob_not_found"})
                else:
                    self._send_frame(404, {0: "not_found"})

            def do_PUT(self):
                ok, body = self._read_and_auth("PUT")
                if not ok:
                    return
                if self.path.startswith("/p/b/"):
                    expected = self.path[5:]
                    try:
                        node.blobs.put_blob(body, expected_hex=expected)
                        self._send_frame(200, {0: "ok"})
                    except ValueError as exc:
                        self._send_frame(400, {0: str(exc)})
                else:
                    self._send_frame(404, {0: "not_found"})

            def do_POST(self):
                ok, body = self._read_and_auth("POST")
                if not ok:
                    return
                req = decode_frame(body) if body else {}
                if self.path == "/t":
                    # Prefix-hash cache resolution (key 8 = prefix_hash 16B, key 9 = full prefix bytes)
                    if 9 in req and isinstance(req[9], bytes):
                        ph = hashlib.sha256(req[9]).digest()[:16]
                        node.prefix_cache[ph] = req[9]
                    elif 8 in req and isinstance(req[8], bytes):
                        cached = node.prefix_cache.get(req[8])
                        if cached is None:
                            self._send_frame(409, {0: "prefix_miss"})
                            return
                        req[9] = cached
                    if node.task_handler is not None:
                        res = node.task_handler(req)
                    else:
                        # Direct single-worker generation
                        prompt_str = req.get(3, "")
                        if isinstance(prompt_str, bytes):
                            prompt_str = str(unpack_tokens(prompt_str))
                        lora = req.get(4)
                        if lora:
                            node.engine.swap_lora(lora)
                        want_metrics = bool(req.get(10, 0))
                        if want_metrics and hasattr(node.engine, "generate_with_metrics"):
                            cands, metrics = node.engine.generate_with_metrics(
                                prompt=prompt_str,
                                max_tokens=int(req.get(5, 64)),
                                temperature=float(req.get(6, 0.0)),
                                seed=int(req.get(7, 0)),
                                n_samples=1,
                            )
                            res = {
                                0: node.peer_id,
                                1: cands[0] if cands else "",
                                2: round(float(metrics.get("mean_entropy", 0.0)), 4),
                                3: round(float(metrics.get("max_entropy", 0.0)), 4),
                            }
                        else:
                            cands = node.engine.generate(
                                prompt=prompt_str,
                                max_tokens=int(req.get(5, 64)),
                                temperature=float(req.get(6, 0.0)),
                                seed=int(req.get(7, 0)),
                                n_samples=1,
                            )
                            res = {0: node.peer_id, 1: cands[0] if cands else ""}
                    self._send_frame(200, res)
                elif self.path == "/p/o":
                    # Hop offer: inspect manifest and reply with ONLY missing blob hashes!
                    hop_id = req[0]
                    base_hex = req[2].hex()
                    loras = req[3]
                    delta_hex = req[4].hex()
                    state_hex = req[5].hex()
                    needed = []
                    if not node.blobs.has_blob(base_hex) and base_hex != node.engine.info()["base_sha256"]:
                        needed.append(req[2])
                    for lname, lh in loras:
                        if not lname.lower().endswith(".safetensors"):
                            self._send_frame(400, {0: f"rejected_lora_ext:{lname}"})
                            return
                        if not node.blobs.has_blob(lh.hex()):
                            needed.append(lh)
                    if not node.blobs.has_blob(delta_hex):
                        needed.append(req[4])
                    if not node.blobs.has_blob(state_hex):
                        needed.append(req[5])
                    node.pending_hops[hop_id] = req
                    self._send_frame(200, {0: needed, 1: req[6]})
                elif self.path == "/p/c":
                    # Atomic hop commit: validate all blobs, merge Cachalot delta, restore state
                    hop_id = req[0]
                    manifest = node.pending_hops.pop(hop_id, None)
                    if manifest is None:
                        self._send_frame(404, {0: "unknown_hop"})
                        return
                    import zlib
                    delta_raw = node.blobs.get_blob(manifest[4].hex())
                    delta_rows = decode_frame(delta_raw)
                    sync_stats = node.memory.apply_compact_delta(delta_rows)
                    state_raw = zlib.decompress(node.blobs.get_blob(manifest[5].hex()))
                    tok_ids = unpack_tokens(state_raw)
                    node.active_sessions[hop_id] = tok_ids
                    for lname, lh in manifest[3]:
                        raw_l = node.blobs.get_blob(lh.hex())
                        ok_l, reason_l, _ = node.blobs.install_lora(lname, raw_l, expected_base_sha256=node.engine.info()["base_sha256"])
                        if not ok_l:
                            self._send_frame(400, {0: reason_l})
                            return
                    self._send_frame(200, {0: "active", 1: len(tok_ids), 2: sync_stats})
                elif self.path == "/f":
                    # Signed local-device file action (enforces THIS device's own LocalFilePolicy!)
                    if node.file_policy is None:
                        self._send_frame(403, {0: "file_policy_disabled"})
                        return
                    action_map = {0: "fs_list", 1: "fs_read", 2: "fs_write"}
                    act_raw = req.get(0)
                    act_name = action_map.get(act_raw, str(act_raw)) if isinstance(act_raw, int) else str(act_raw)
                    tool_obj = {
                        "action": act_name,
                        "path": req.get(1, ""),
                        "content": req.get(2, ""),
                        "patch_target": req.get(3),
                        "start_line": req.get(4, 1),
                        "end_line": req.get(5),
                    }
                    f_res = node.file_policy.dispatch_tool_call(tool_obj)
                    self._send_frame(200, f_res)
                else:
                    self._send_frame(404, {0: "not_found"})

        self._server = _ThreadedHTTPServer((self.host, self.port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
