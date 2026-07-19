"""Minimal UR Dashboard Server client (port 29999) — pure Python, no deps.

The Dashboard Server can load/play/stop Polyscope programs and query robot
state. Reference: Universal Robots "Dashboard Server" client interface manual
(e-Series / PolyScope 5.x).
"""

from __future__ import annotations

import socket


class DashboardClient:
    def __init__(self, host: str, port: int = 29999, timeout: float = 3.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None

    def connect(self) -> str:
        self.sock = socket.create_connection((self.host, self.port), self.timeout)
        self.sock.settimeout(self.timeout)
        return self._readline()  # banner

    def _readline(self) -> str:
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = self.sock.recv(1)
            if not chunk:
                break
            buf += chunk
        return buf.decode().strip()

    def send(self, cmd: str) -> str:
        self.sock.sendall((cmd.strip() + "\n").encode())
        return self._readline()

    def close(self) -> None:
        if self.sock:
            self.sock.close()
            self.sock = None
