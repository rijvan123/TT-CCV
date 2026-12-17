"""Exposure-limiting transformations of Table 4 (Section 3.7).

* host names and user accounts -> keyed HMAC-SHA-256 pseudonyms before embedding;
* IP addresses and ports       -> pseudonymised identifiers; ports reduced to a service class,
                                  only flow statistics enter the model as numbers;
* file paths and command lines -> abstracted to an operation / location type;
* absolute timestamps          -> the model sees offsets from the first record only
                                  (absolute times stay in the custody layer);
* audit record                 -> SHA-256 digests and audit metadata only (see ttccv.audit).

These are exposure-limiting steps, not a formal privacy mechanism; no privacy guarantee is claimed.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re


class Pseudonymizer:
    """Keyed HMAC-SHA-256 pseudonyms. The key must stay with the data owner."""

    def __init__(self, key: bytes | str | None = None):
        if key is None:
            key = os.environ.get("TTCCV_PSEUDONYM_KEY", "")
        if isinstance(key, str):
            key = key.encode("utf-8")
        if not key:
            key = os.urandom(32)
        self._key = key

    def text(self, value: object, length: int = 16) -> str:
        digest = hmac.new(self._key, str(value).encode("utf-8"), hashlib.sha256).hexdigest()
        return digest[:length]

    def int64(self, value: object) -> int:
        """Non-negative 63-bit integer pseudonym (used for lineage keys)."""
        digest = hmac.new(self._key, str(value).encode("utf-8"), hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


_SYS = re.compile(r"(\\windows\\|/windows/|system32|syswow64|^/usr/|^/bin/|^/sbin/|^/lib|^/etc/|^/boot/)", re.I)
_TMP = re.compile(r"(\\temp\\|/tmp/|/var/tmp/|\\appdata\\local\\temp)", re.I)
_USER = re.compile(r"(\\users\\|^/home/|^/root/|\\documents and settings\\)", re.I)
_PROG = re.compile(r"(\\program files|^/opt/|^/usr/local/)", re.I)
_DEV = re.compile(r"(^/dev/|^/proc/|^/sys/|^\\device\\)", re.I)
_EXT = {
    "exe": {"exe", "dll", "sys", "so", "elf", "bin", "com", "scr", "msi"},
    "script": {"ps1", "bat", "cmd", "sh", "py", "js", "vbs", "pl", "rb", "php", "jar"},
    "doc": {"doc", "docx", "xls", "xlsx", "ppt", "pptx", "pdf", "txt", "rtf", "csv", "odt"},
    "archive": {"zip", "rar", "7z", "tar", "gz", "bz2", "xz", "cab"},
    "config": {"ini", "cfg", "conf", "xml", "json", "yaml", "yml", "reg"},
}


def abstract_path(path: str | None) -> str:
    """Reduce a file path or command line to '<location>.<extension class>'."""
    if not path:
        return "none"
    p = str(path).strip().strip('"').lower()
    if p.startswith("\\\\") or p.startswith("//"):
        loc = "net"
    elif _DEV.search(p):
        loc = "dev"
    elif _TMP.search(p):
        loc = "tmp"
    elif _SYS.search(p):
        loc = "sys"
    elif _PROG.search(p):
        loc = "prog"
    elif _USER.search(p):
        loc = "user"
    else:
        loc = "other"
    name = re.split(r"[\\/]", p.split(" ")[0])[-1]
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    ext_class = next((k for k, v in _EXT.items() if ext in v), "other" if ext else "none")
    return f"{loc}.{ext_class}"


def port_class(port: object) -> str:
    """Service class of a port number (raw port numbers never enter the model)."""
    try:
        p = int(float(port))
    except (TypeError, ValueError):
        return "none"
    if p in (80, 443, 8080, 8443, 8000):
        return "web"
    if p == 53:
        return "dns"
    if p in (25, 110, 143, 465, 587, 993, 995):
        return "mail"
    if p in (20, 21, 22, 69, 139, 445, 2049):
        return "file"
    if p in (23, 3389, 5900, 5985, 5986):
        return "remote"
    if p in (123, 161, 162, 514, 1900, 5353):
        return "infra"
    if p >= 49152:
        return "ephemeral"
    if p >= 1024:
        return "registered"
    return "wellknown"
