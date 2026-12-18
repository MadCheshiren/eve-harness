"""Local-device file policy (read roots, dynamic write allowlist, staged edits) & safe fs_list/fs_read/fs_write."""

from __future__ import annotations

import difflib
import json
import os
import time
from pathlib import Path
from typing import Any

from .hop_sync import detect_secret
from .tools import validate_sandbox_path

MAX_READ_BYTES = 16_384
MAX_WRITE_BYTES = 262_144  # 256 KB cap per file write
BLOCKED_NAMES = {".env", ".env.local", ".env.production", "policy.json", "peers.json", "id_rsa", "id_ed25519"}
BLOCKED_EXTS = {".pem", ".key", ".p12", ".pfx", ".pt", ".pth", ".pkl"}
BLOCKED_DIR_PARTS = {".ssh", ".aws", ".gnupg", ".git"}


def _is_sensitive_path(resolved: Path) -> str | None:
    name_low = resolved.name.lower()
    if name_low in BLOCKED_NAMES or name_low.startswith(".env."):
        return f"blocked_sensitive_file:{resolved.name}"
    if resolved.suffix.lower() in BLOCKED_EXTS:
        return f"blocked_sensitive_ext:{resolved.suffix}"
    for part in resolved.parts:
        if part.lower() in BLOCKED_DIR_PARTS:
            return f"blocked_sensitive_dir:{part}"
    return None


class LocalFilePolicy:
    """Per-device file access controller supporting read roots, dynamic write allowlist, and staged approval."""

    def __init__(self, policy_path: str, read_roots: list[str] | None = None, write_allow: list[str] | None = None):
        self.policy_path = Path(policy_path).resolve()
        self.policy_path.parent.mkdir(parents=True, exist_ok=True)
        self.staged_dir = self.policy_path.parent / "staged_edits"
        self.staged_dir.mkdir(parents=True, exist_ok=True)

        if self.policy_path.is_file():
            data = json.loads(self.policy_path.read_text(encoding="utf-8"))
            self.read_roots: list[str] = [str(Path(p).resolve()) for p in data.get("read_roots", [])]
            self.write_allow: list[str] = [str(Path(p).resolve()) for p in data.get("write_allow", [])]
        else:
            self.read_roots = [str(Path(p).resolve()) for p in (read_roots or [])]
            self.write_allow = [str(Path(p).resolve()) for p in (write_allow or [])]
            self.save()

        self._staged: dict[str, dict[str, Any]] = {}
        self._seq = 0

    def save(self):
        tmp = self.policy_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"read_roots": self.read_roots, "write_allow": self.write_allow}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.policy_path)

    def grant_write(self, target_path: str, scope: str = "folder") -> str:
        """Adds a specific file OR folder to the persistent write allowlist (no more asking inside it!)."""
        res = Path(target_path).resolve(strict=False)
        is_file_like = res.is_file() or ((not res.is_dir()) and bool(res.suffix))
        grant_target = str(res.parent if (scope == "folder" and is_file_like) else res)
        if grant_target not in self.write_allow:
            self.write_allow.append(grant_target)
        # Ensure granted target is also readable
        if not self._in_roots(res, self.read_roots):
            self.read_roots.append(grant_target)
        self.save()
        return grant_target

    def revoke_write(self, target_path: str):
        res = str(Path(target_path).resolve(strict=False))
        self.write_allow = [p for p in self.write_allow if p != res]
        self.save()

    @staticmethod
    def _in_roots(resolved: Path, roots: list[str]) -> bool:
        for r in roots:
            rr = Path(r).resolve(strict=False)
            if resolved == rr:
                return True
            try:
                resolved.relative_to(rr)
                return True
            except ValueError:
                continue
        return False

    def _check_access(self, target_path: str, for_write: bool = False) -> tuple[bool, str, Path | None]:
        # Must live inside read_roots or write_allow
        all_roots = list(dict.fromkeys(self.read_roots + self.write_allow))
        ok, reason, resolved = validate_sandbox_path(target_path, all_roots)
        if not ok or resolved is None:
            return False, reason, None
        # Never let Eve read or edit her own policy file or sensitive secrets
        if resolved == self.policy_path:
            return False, "blocked_self_policy_edit", None
        sens = _is_sensitive_path(resolved)
        if sens is not None:
            return False, sens, None
        return True, "ok", resolved

    # ------------------------------------------------------------------
    # Action 1: fs_list (browse an allowed folder cleanly)
    # ------------------------------------------------------------------
    def fs_list(self, dir_path: str, max_entries: int = 80) -> dict[str, Any]:
        ok, reason, resolved = self._check_access(dir_path, for_write=False)
        if not ok or resolved is None:
            return {"pass": False, "score": -1e9, "feedback": reason, "entries": []}
        if not resolved.is_dir():
            return {"pass": False, "score": 0.0, "feedback": "not_a_directory", "entries": []}

        entries = []
        for child in sorted(resolved.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if _is_sensitive_path(child) is not None or child.resolve() == self.policy_path:
                continue
            kind = "dir" if child.is_dir() else "file"
            sz = 0 if child.is_dir() else child.stat().st_size
            entries.append({"name": child.name, "type": kind, "bytes": sz})
            if len(entries) >= max_entries:
                break
        return {"pass": True, "score": 1.0, "feedback": f"listed {len(entries)} items", "entries": entries}

    # ------------------------------------------------------------------
    # Action 2: fs_read (read file or line slice safely)
    # ------------------------------------------------------------------
    def fs_read(self, file_path: str, start_line: int = 1, end_line: int | None = None) -> dict[str, Any]:
        ok, reason, resolved = self._check_access(file_path, for_write=False)
        if not ok or resolved is None:
            return {"pass": False, "score": -1e9, "feedback": reason, "content": ""}
        if not resolved.is_file():
            return {"pass": False, "score": 0.0, "feedback": "file_not_found", "content": ""}

        raw = resolved.read_bytes()[:MAX_READ_BYTES].decode("utf-8", errors="replace")
        lines = raw.splitlines()
        s_idx = max(1, int(start_line)) - 1
        e_idx = len(lines) if end_line is None else min(len(lines), int(end_line))
        snippet = "\n".join(lines[s_idx:e_idx])
        return {
            "pass": True,
            "score": 1.0,
            "feedback": f"read lines {s_idx + 1}-{e_idx} ({len(snippet)} chars)",
            "content": snippet,
            "path": str(resolved),
        }

    # ------------------------------------------------------------------
    # Action 3: fs_write (direct write if in write_allow; else staged approval!)
    # ------------------------------------------------------------------
    def _commit_atomic_write(self, resolved: Path, content: str) -> dict[str, Any]:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        backup_path = None
        if resolved.is_file():
            backup_path = str(resolved.with_suffix(resolved.suffix + ".bak"))
            Path(backup_path).write_bytes(resolved.read_bytes())
        tmp = resolved.with_suffix(resolved.suffix + ".eve_tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, resolved)
        return {
            "pass": True,
            "status": "written",
            "score": 1.0,
            "path": str(resolved),
            "bytes": len(content.encode("utf-8")),
            "backup": backup_path,
            "feedback": f"wrote {len(content.encode('utf-8'))} bytes to {resolved.name}",
        }

    def fs_write(self, file_path: str, content: str, patch_target: str | None = None) -> dict[str, Any]:
        """Writes or patches a file. Auto-writes if path is in write_allow; otherwise stages for 1-click approval."""
        ok, reason, resolved = self._check_access(file_path, for_write=True)
        if not ok or resolved is None:
            return {"pass": False, "status": "denied", "score": -1e9, "feedback": reason}

        if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
            return {"pass": False, "status": "denied", "score": -1e9, "feedback": "exceeds_max_write_bytes"}

        sec = detect_secret(content)
        if sec is not None:
            return {"pass": False, "status": "denied", "score": -1e9, "feedback": f"secret_blocked:{sec}"}

        # Support targeted text replacement (patch mode) in addition to full-file write
        old_text = resolved.read_text(encoding="utf-8", errors="replace") if resolved.is_file() else ""
        if patch_target is not None:
            if patch_target not in old_text:
                return {"pass": False, "status": "error", "score": 0.0, "feedback": "patch_target_not_found"}
            new_text = old_text.replace(patch_target, content, 1)
        else:
            new_text = content

        # If this file OR any parent folder is already in write_allow -> write right away with zero nagging!
        if self._in_roots(resolved, self.write_allow):
            return self._commit_atomic_write(resolved, new_text)

        # Otherwise stage cleanly in review inbox with a short unified diff
        self._seq += 1
        edit_id = f"edit_{self._seq:04d}"
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile=f"a/{resolved.name}",
                tofile=f"b/{resolved.name}",
                lineterm="",
                n=2,
            )
        )
        diff_preview = "\n".join(diff_lines[:40])
        self._staged[edit_id] = {
            "edit_id": edit_id,
            "path": str(resolved),
            "new_text": new_text,
            "diff_preview": diff_preview,
            "created_ts": time.time(),
            "status": "pending",
        }
        return {
            "pass": True,
            "status": "staged_for_approval",
            "edit_id": edit_id,
            "score": 0.5,
            "path": str(resolved),
            "diff_preview": diff_preview,
            "feedback": f"staged as {edit_id}; approve with remember='file' or 'folder' to allow future writes automatically",
        }

    def list_staged_edits(self) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in item.items() if k != "new_text"}
            for item in self._staged.values()
            if item["status"] == "pending"
        ]

    def approve_edit(self, edit_id: str, remember: str = "none") -> dict[str, Any]:
        """Approves a staged edit. remember='file' or 'folder' promotes it to the persistent write allowlist!"""
        item = self._staged.get(edit_id)
        if not item or item["status"] != "pending":
            return {"pass": False, "feedback": f"unknown_or_resolved_edit:{edit_id}"}
        resolved = Path(item["path"])
        res = self._commit_atomic_write(resolved, item["new_text"])
        item["status"] = "approved"
        granted = None
        if remember == "file":
            granted = self.grant_write(str(resolved), scope="file")
        elif remember == "folder":
            granted = self.grant_write(str(resolved.parent), scope="folder")
        res["granted_write_allow"] = granted
        return res

    def reject_edit(self, edit_id: str) -> dict[str, Any]:
        item = self._staged.get(edit_id)
        if not item or item["status"] != "pending":
            return {"pass": False, "feedback": f"unknown_or_resolved_edit:{edit_id}"}
        item["status"] = "rejected"
        return {"pass": True, "status": "rejected", "edit_id": edit_id}

    # ------------------------------------------------------------------
    # Unified <|tool_call|> Dispatcher (Connects Eve JSON -> File Tools)
    # ------------------------------------------------------------------
    def dispatch_tool_call(self, tool_obj: dict[str, Any]) -> dict[str, Any]:
        """Executes fs_list, fs_read, or fs_write from an Eve <|tool_call|> JSON dict."""
        action = tool_obj.get("action")
        if action == "fs_list":
            return self.fs_list(str(tool_obj.get("path", "")))
        if action == "fs_read":
            return self.fs_read(
                str(tool_obj.get("path", "")),
                start_line=int(tool_obj.get("start_line", 1)),
                end_line=tool_obj.get("end_line"),
            )
        if action == "fs_write":
            return self.fs_write(
                str(tool_obj.get("path", "")),
                str(tool_obj.get("content", "")),
                patch_target=tool_obj.get("patch_target"),
            )
        return {"pass": False, "status": "unknown_action", "score": 0.0, "feedback": f"unsupported_action:{action}"}
