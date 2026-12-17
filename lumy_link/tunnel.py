"""Long-lived SSH tunnels from this device to a remote, with reconnect.

Forward specs (local side binds 127.0.0.1 unless --bind says otherwise):

    8888                  local 8888  -> remote 127.0.0.1:8888
    9000:8888             local 9000  -> remote 127.0.0.1:8888
    15432:db.lan:5432     local 15432 -> db.lan:5432 as seen from the remote
    R:3000                remote 127.0.0.1:3000 -> this device's 127.0.0.1:3000
    R:3000:localhost:5173 remote 127.0.0.1:3000 -> this device's localhost:5173
    D:1080                SOCKS proxy on local 1080, exiting at the remote

A tunnel uses its own SSH connection (not the shared ControlMaster), so it
survives `lumy` commands closing theirs, and it reconnects with backoff when the
network drops. `--background` detaches it; `lumy tunnel ls` / `stop` manage it.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from .remotes import Remote
from .transport import SshTransport, TransportError, cache_dir, unshared

_HOSTPART = r"[A-Za-z0-9._-]+|\[[0-9a-fA-F:]+\]"
_FWD = re.compile(rf"^(?:(?P<k>[LRD]):)?(?P<a>\d{{1,5}})(?::(?:(?P<h>{_HOSTPART}):)?(?P<b>\d{{1,5}}))?$")
_BIND = re.compile(r"^(127\.0\.0\.1|localhost|0\.0\.0\.0|::1|\*|[0-9.]+|[0-9a-fA-F:]+)$")


class TunnelError(ValueError):
    pass


def parse_forward(spec: str, bind: str = "127.0.0.1") -> tuple[str, str]:
    """Turn a short spec into an (ssh flag, ssh argument) pair."""
    m = _FWD.match(spec.strip())
    if not m:
        raise TunnelError(f"bad forward {spec!r} (e.g. 8888, 9000:8888, 15432:db:5432, R:3000, D:1080)")
    if not _BIND.match(bind):
        raise TunnelError(f"bad bind address {bind!r}")
    kind, a, host, b = m.group("k") or "L", int(m.group("a")), m.group("h"), m.group("b")
    for p in (a, int(b) if b else a):
        if not 0 < p < 65536:
            raise TunnelError(f"port out of range in {spec!r}")
    bind_s = f"[{bind}]" if ":" in bind and not bind.startswith("[") else bind
    if kind == "D":
        if b:
            raise TunnelError("D: takes just a port")
        return "-D", f"{bind_s}:{a}"
    target_host = host or "127.0.0.1"
    target_port = int(b) if b else a
    if kind == "R":
        # The remote end always binds its loopback; exposing it wider is the server's call.
        return "-R", f"127.0.0.1:{a}:{target_host}:{target_port}"
    return "-L", f"{bind_s}:{a}:{target_host}:{target_port}"


def tunnel_argv(remote: Remote, forwards: list[tuple[str, str]]) -> list[str]:
    # A connection of its own, so it reconnects independently of the shared one.
    argv = ["ssh", *unshared(SshTransport(remote).ssh_opts()),
            "-o", "ExitOnForwardFailure=yes", "-N", "-T"]
    for flag, arg in forwards:
        argv += [flag, arg]
    return argv + ["--", remote.host]


def state_dir() -> Path:
    d = cache_dir() / "tunnels"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def run_forever(argv: list[str], *, log=sys.stderr, max_backoff: float = 30.0,
                stop_after: int | None = None) -> int:
    """Run ssh, restart it when it drops. Returns when interrupted (or after stop_after tries)."""
    backoff, tries = 1.0, 0
    while True:
        tries += 1
        started = time.monotonic()
        p = subprocess.Popen(argv)
        try:
            rc = p.wait()
        except KeyboardInterrupt:
            p.terminate()
            p.wait()
            return 0
        lived = time.monotonic() - started
        if stop_after is not None and tries >= stop_after:
            return rc
        if lived > 60:
            backoff = 1.0
        print(f"lumy tunnel: ssh exited ({rc}) after {lived:.0f}s; reconnecting in {backoff:.0f}s",
              file=log, flush=True)
        try:
            time.sleep(backoff)
        except KeyboardInterrupt:
            return 0
        backoff = min(backoff * 2, max_backoff)


def start_background(name: str, remote: Remote, forwards: list[tuple[str, str]], specs: list[str]) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", name):
        raise TunnelError(f"bad tunnel name {name!r}")
    existing = {t["name"]: t for t in list_tunnels()}
    if name in existing and existing[name]["alive"]:
        raise TunnelError(f"tunnel {name!r} is already running (pid {existing[name]['pid']})")
    argv = tunnel_argv(remote, forwards)
    d = state_dir()
    log = open(d / f"{name}.log", "ab")  # noqa: SIM115 - handed to the detached child
    p = subprocess.Popen([sys.executable, "-m", "lumy_link.tunnel", json.dumps(argv)],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    info = {"name": name, "pid": p.pid, "remote": remote.name, "forwards": specs,
            "started": int(time.time())}
    (d / f"{name}.json").write_text(json.dumps(info))
    return info


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # not a zombie / not a recycled pid running something else
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
        return b"lumy_link.tunnel" in cmd
    except OSError:
        return True  # no /proc (macOS): trust kill(0)


def list_tunnels() -> list[dict]:
    out = []
    for f in sorted(state_dir().glob("*.json")):
        try:
            info = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        info["alive"] = _alive(int(info.get("pid", 0)))
        out.append(info)
    return out


def stop(name: str) -> bool:
    f = state_dir() / f"{name}.json"
    if not f.is_file():
        return False
    info = json.loads(f.read_text())
    pid = int(info["pid"])
    if _alive(pid):
        try:
            os.killpg(pid, signal.SIGTERM)   # the loop and its ssh child
        except ProcessLookupError:
            pass
    f.unlink()
    return True


def _child_main() -> int:
    argv = json.loads(sys.argv[1])
    if not (isinstance(argv, list) and argv and argv[0] == "ssh"):
        raise TransportError("refusing to run a non-ssh tunnel command")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    return run_forever(argv)


if __name__ == "__main__":
    sys.exit(_child_main())
