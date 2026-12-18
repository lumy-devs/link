"""How commands and files reach a remote: OpenSSH (multiplexed) or this machine.

SSH connections are shared through a ControlMaster socket under
~/.cache/lumy/ssh, so `lumy run` after `lumy up` costs no new handshake and a
password/2FA/hardware-key prompt happens once per ten minutes, not per command.
Host keys are checked exactly as plain `ssh` would: nothing here turns that off.

Every remote script is passed as one `sh -c` argument built with shlex.quote,
so the remote login shell (bash, zsh, fish ...) only ever sees one quoted word.
"""
from __future__ import annotations

import functools
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from .remotes import Remote

DEFAULT_EXCLUDES = (".venv", "venv", "__pycache__", "*.pyc", ".mypy_cache", ".pytest_cache",
                    ".ruff_cache", "node_modules", ".lumy", ".DS_Store", ".cache",
                    # credentials never leave this device, even when the project is a home folder
                    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".git-credentials",
                    ".pypirc")
# Hybrid post-quantum key exchanges, strongest first (OpenSSH 9.9+ / 8.5+).
_SNTRUP = "sntrup761x25519-sha512"
PQ_KEX = ("mlkem768x25519-sha256", _SNTRUP, _SNTRUP + "@" + "openssh.com")   # (split: not an address)
_MUX = ("ControlMaster", "ControlPath", "ControlPersist")


@functools.lru_cache(maxsize=1)
def local_pq_kex() -> tuple[str, ...]:
    """The post-quantum key exchanges this machine's ssh supports."""
    try:
        have = subprocess.run(["ssh", "-Q", "kex"], capture_output=True, text=True, check=False).stdout.split()
    except OSError:
        return ()
    return tuple(k for k in PQ_KEX if k in have)


def kex_options(mode: str, name: str = "NAME") -> list[str]:
    if mode == "classic":
        return []
    have = local_pq_kex()
    if not have:
        if mode == "pq":
            raise TransportError("this machine's OpenSSH has no post-quantum key exchange (OpenSSH 9.0+ "
                                 f"does; see `ssh -V`). Upgrade it, or allow classic: lumy remote kex {name} prefer")
        return []
    return ["-o", f"KexAlgorithms={'^' if mode == 'prefer' else ''}{','.join(have)}"]


def is_pq(kex: str) -> bool:
    return kex in PQ_KEX


def via_chain(r: Remote, lookup=None) -> list[Remote]:
    """The hops in front of r, nearest last."""
    if lookup is None:
        from .remotes import Store
        lookup = Store.load().remotes.get
    chain, seen, cur = [], {r.name}, r
    while cur.via:
        hop = lookup(cur.via)
        if hop is None:
            raise TransportError(f"{cur.name}: via {cur.via!r} is not a remote here (lumy remote ls)")
        if hop.name in seen:
            raise TransportError(f"{r.name}: via loop ({' -> '.join([*seen, hop.name])})")
        seen.add(hop.name)
        chain.insert(0, hop)
        cur = hop
    return chain


def proxy_command(r: Remote, lookup=None) -> str:
    """`ssh <hop's own options> -W %h:%p hop`; a hop with its own via nests the same way.
    ssh expands % tokens in ProxyCommand, so literal ones are doubled."""
    hop = via_chain(r, lookup)[-1]
    args = ["ssh", *unshared(SshTransport(hop, lookup).ssh_opts()), "-o", "ClearAllForwardings=yes", "-T"]
    q = shlex.join([a.replace("%", "%%") for a in args])
    return f"{q} -W %h:%p -- {shlex.quote(hop.host.replace('%', '%%'))}"


def config_problem(opts: list[str], host: str) -> str | None:
    """A hint if ssh refuses to start because of the ssh config itself."""
    try:
        p = subprocess.run(["ssh", "-G", *opts, "--", host], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode == 0:
        return None
    m = re.search(r"^(\S+): line (\d+): Bad configuration option: (\S+)", p.stderr, re.MULTILINE)
    if m:
        f, line, opt = m.groups()
        try:                              # ssh reports it lowercased; name it as written
            written = Path(f).expanduser().read_text().splitlines()[int(line) - 1].split()[0].split("=")[0]
            opt = written if written.lower() == opt.lower() else opt
        except (OSError, IndexError, ValueError):
            pass
        return (f"{f} line {line}: this ssh doesn't know {opt!r} (an option from another OpenSSH, e.g. "
                f"macOS's UseKeychain). Add `IgnoreUnknown {opt}` as the first line of {f}")
    first = p.stderr.strip().splitlines()[:1]
    return f"ssh rejects its config: {first[0]}" if first else None


def remote_folder(path: str) -> str:
    """A folder on the remote as the user wrote it: absolute, or ~/... (relative means under ~, like scp)."""
    p = path.strip()
    if not p or any(c in p for c in "\0\n\r") or p.startswith("~") and not (p == "~" or p.startswith("~/")):
        raise TransportError(f"bad remote folder {path!r} (use /abs/path or ~/path)")
    p = p if p.startswith(("/", "~")) else f"~/{p}"
    return p.rstrip("/") or "/"


def remote_dir_expr(p: str) -> str:
    """Shell expression for a remote_folder() path."""
    if p == "~":
        return '"$HOME"'
    if p.startswith("~/"):
        return '"$HOME"/' + shlex.quote(p[2:])
    return shlex.quote(p)


def unshared(opts: list[str]) -> list[str]:
    """The same options for a connection of its own (no ControlMaster reuse)."""
    out, skip = [], False
    for i, o in enumerate(opts):
        if skip:
            skip = False
            continue
        if o == "-o" and opts[i + 1].split("=")[0] in _MUX:
            skip = True
            continue
        out.append(o)
    return [*out, "-o", "ControlMaster=no", "-o", "ControlPath=none"]


# Prepended to every remote script: user-installed tools (uv, micromamba) live here.
PATH_FIX = 'PATH="$HOME/.local/bin:$HOME/.cargo/bin:$HOME/bin:/usr/local/bin:$PATH"; export PATH\n'


class TransportError(RuntimeError):
    pass


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "lumy"


def control_dir() -> Path:
    """Where ControlMaster sockets live. Unix socket paths max out near 104 bytes and
    ssh appends %C (40) plus a 17-byte temp suffix, so a deep cache dir falls back to
    a private directory under /tmp."""
    d = cache_dir() / "ssh"
    if len(str(d)) + 60 > 100:
        d = Path("/tmp") / f"lumy-{os.getuid()}"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = d.stat()
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise TransportError(f"{d} must be owned by you and not group/world accessible")
    return d


def _git_files(root: Path) -> list[str] | None:
    """Tracked + untracked-but-not-ignored files, or None outside a git repo."""
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "-co", "--exclude-standard"],
                             capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    files = [f for f in out.decode().split("\0") if f and (root / f).exists()]
    return files


class Transport:
    remote: Remote
    at: str | None = None

    def dest(self, project: str) -> str:
        return f"work/{project}"

    def remote_base(self) -> str:
        """Shell expression for the remote work dir (unquoted $HOME, quoted rest)."""
        w = self.remote.workdir
        return shlex.quote(w) if w.startswith("/") else f'"$HOME"/{shlex.quote(w)}'

    def run(self, script: str, *, tty: bool = False, capture: bool = False, check: bool = True,
            forwards: tuple[str, ...] = (), input: bytes | None = None,
            stdout_only: bool = False, stdin: bool = False) -> subprocess.CompletedProcess:
        """Run a script remotely. capture: stdout+stderr; stdout_only: capture stdout,
        let stderr (build logs, progress) through to the terminal. stdin: hand this
        process's stdin to the remote command; only the user's own command gets it,
        so `cat data | lumy run -- prog` isn't eaten by a probe or build step first."""
        raise NotImplementedError

    def sync_up(self, root: Path, dest_rel: str, *, excludes=(), delete: bool = False,
                skip_top=()) -> None:
        raise NotImplementedError

    def sync_down(self, src_rel: str, local: Path) -> None:
        raise NotImplementedError

    def workspace(self, project: str, root: Path) -> str:
        """Shell expression for the project's workspace on the remote."""
        raise NotImplementedError


class LocalTransport(Transport):
    """This machine. The project directory itself is the workspace: nothing is copied."""

    def __init__(self, remote: Remote):
        self.remote = remote

    def run(self, script, *, tty=False, capture=False, check=True, forwards=(), input=None,
            stdout_only=False, stdin=False):
        if forwards:
            raise TransportError("port forwards need an SSH remote (local ports are already local)")
        p = subprocess.run(["sh", "-c", PATH_FIX + script], check=False,
                           **_stdin(input, stdin), **_capture(capture, stdout_only))
        if check and p.returncode != 0:
            raise TransportError(_fail_msg(p))
        return p

    def sync_up(self, root, dest_rel, *, excludes=(), delete=False, skip_top=()):
        return None

    def sync_down(self, src_rel, local):
        return None

    def workspace(self, project, root):
        return shlex.quote(str(root))


class SshTransport(Transport):
    at: str | None = None              # remote_folder() to use as the workspace

    def __init__(self, remote: Remote, lookup=None):
        if not shutil.which("ssh"):
            raise TransportError("ssh not found on this machine (install OpenSSH client)")
        self.remote = remote
        self.lookup = lookup
        self.cm_dir = control_dir()

    def ssh_opts(self) -> list[str]:
        r = self.remote
        o = ["-o", "ControlMaster=auto", "-o", f"ControlPath={self.cm_dir}/%C",
             "-o", "ControlPersist=600", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4"]
        if r.port:
            o += ["-p", str(r.port)]
        if r.identity:
            o += ["-i", os.path.expanduser(r.identity), "-o", "IdentitiesOnly=yes"]
        if r.jump:
            o += ["-J", r.jump]
        if r.via:
            o += ["-o", "ProxyCommand=" + proxy_command(r, self.lookup)]
        o += kex_options(r.kex, r.name)
        for opt in r.ssh_options:
            o += ["-o", opt]
        return o

    def ssh_argv(self, script: str | None = None, *, tty: bool = False,
                 forwards: tuple[str, ...] = (), no_command: bool = False) -> list[str]:
        argv = ["ssh", *self.ssh_opts()]
        argv += ["-t"] if tty else ["-T"]
        for f in forwards:
            argv += list(f.split(" ", 1)) if f.startswith("-") else ["-L", f]
        if no_command:
            argv += ["-N", "-o", "ExitOnForwardFailure=yes"]
        argv += ["--", self.remote.host]
        if script is not None:
            argv.append("sh -c " + shlex.quote(PATH_FIX + script))
        return argv

    def run(self, script, *, tty=False, capture=False, check=True, forwards=(), input=None,
            stdout_only=False, stdin=False):
        argv = self.ssh_argv(script, tty=tty, forwards=forwards)
        p = subprocess.run(argv, check=False, **_stdin(input, stdin), **_capture(capture, stdout_only))
        if p.returncode == 255 and check:
            cfg = config_problem(self.ssh_opts(), self.remote.host)
            if cfg:
                raise TransportError(cfg)
            raise TransportError(f"ssh to {self.remote.host} failed (exit 255)"
                                 + (f": {p.stderr.decode(errors='replace').strip()}" if p.stderr else "")
                                 + self._kex_hint())
        if check and p.returncode != 0:
            raise TransportError(_fail_msg(p))
        return p

    def _kex_hint(self) -> str:
        if self.remote.kex != "pq":
            return ""
        return ("\n(if ssh said \"no matching key exchange method\", the server has no post-quantum key "
                f"exchange: upgrade its OpenSSH to 9.0+, or allow classic: lumy remote kex {self.remote.name} prefer)")

    def negotiated_kex(self) -> str | None:
        """Open one fresh connection and report the key exchange it used."""
        argv = ["ssh", *unshared(self.ssh_opts()), "-v", "-o", "BatchMode=yes", "-T", "--", self.remote.host, "exit"]
        p = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False)
        m = re.search(r"kex: algorithm: (\S+)", p.stderr)
        return m.group(1) if m else None

    def _rsync_e(self) -> str:
        return shlex.join(["ssh", *self.ssh_opts(), "-T"])

    def _remote_path(self, rel: str) -> str:
        """rsync's host:path, relative paths land under the remote $HOME."""
        if rel.startswith("/"):
            return f"{self.remote.host}:{rel}"
        if rel.startswith("~"):
            return f"{self.remote.host}:{rel[2:] or '.'}"
        w = self.remote.workdir
        path = f"{w.rstrip('/')}/{rel}" if w.startswith("/") else f"{w}/{rel}"
        return f"{self.remote.host}:{path}"

    def workspace(self, project, root):
        return self._expr(self.at or f"work/{project}")

    def dest(self, project: str) -> str:
        """Where the project goes: a chosen folder (~/x or /x), else work/<project> under the workdir."""
        return self.at or f"work/{project}"

    def _expr(self, rel: str) -> str:
        if rel.startswith(("/", "~")):
            return remote_dir_expr(rel)
        return f"{self.remote_base()}/{shlex.quote(rel)}"

    def sync_up(self, root, dest_rel, *, excludes=(), delete=False, skip_top=()):
        """skip_top: top-level folders not to copy (and never to delete there)."""
        self._guard_workdir()
        self.run(f"mkdir -p {self._expr(dest_rel)}")
        files = _git_files(root)
        own = lumy_config_rel(root)
        if files is not None:
            files = [f for f in files if not _skipped(f, skip_top) and not (own and f.startswith(f"{own}/"))]
        excl = [*DEFAULT_EXCLUDES, *excludes]
        if shutil.which("rsync") and self._remote_has("rsync"):
            argv = ["rsync", "-az", "--human-readable", "-e", self._rsync_e()]
            if files is not None:
                files = [f for f in files if not _excluded(f, excl)]
                argv += ["--files-from=-", "--from0"]
            else:
                argv += [f"--exclude=/{d}/" for d in sorted(skip_top)]   # anchored: top level only
                argv += [f"--exclude=/{own}/"] if own else []
                argv += [f"--exclude={e}" for e in excl]
                if delete:
                    argv += ["--delete"]
            argv += ["--", f"{root}/", self._remote_path(dest_rel) + "/"]
            stdin = b"\0".join(f.encode() for f in files) if files is not None else None
            p = subprocess.run(argv, check=False, stderr=subprocess.PIPE,
                               **({"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}))
            if p.returncode != 0:
                raise TransportError(self._copy_failed(p.returncode, p.stderr.decode(errors="replace").splitlines()))
            if delete and files is not None:
                self._delete_missing(root, dest_rel, files, skip_top)
            return
        self._tar_up(root, dest_rel, files, excl, skip_top)

    def _copy_failed(self, rc: int, lines: list[str]) -> str:
        for line in lines[:5]:
            print(line, file=sys.stderr)
        if len(lines) > 5:
            print(f"... and {len(lines) - 5} more", file=sys.stderr)
        msg = f"copying to {self.remote.name} failed (exit {rc})"
        if any("quota exceeded" in x.lower() or "no space left" in x.lower() for x in lines):
            msg += (f": {self.remote.name} is out of space where lumy keeps its copy ({self.remote.workdir}). "
                    "Free some there, or keep lumy's copies on that machine's local disk: "
                    f"lumy remote workdir {self.remote.name} local")
        return msg

    def _guard_workdir(self) -> None:
        """A work dir in a shared temp folder must be ours: nobody else may plant it first."""
        w = self.at if self.at and self.at.startswith("/") else self.remote.workdir
        if not w.startswith(("/tmp/", "/var/tmp/")):
            return
        top = "/".join(w.split("/")[:3])
        q = shlex.quote(top)
        p = self.run(f'mkdir -m 700 {q} 2>/dev/null || true; [ -d {q} ] && [ ! -L {q} ] && [ -O {q} ]',
                     check=False)
        if p.returncode != 0:
            raise TransportError(f"{top} on {self.remote.name} exists but isn't yours; pick another "
                                 f"work dir (lumy remote workdir {self.remote.name} PATH)")

    def _delete_missing(self, root, dest_rel, files, skip_top=()):
        """With --files-from rsync can't delete; remove remote files git no longer lists.
        Folders you chose not to sync are left alone."""
        keep = "\n".join(files)
        dest = self._expr(dest_rel)
        protect = "".join(f" ! -path {shlex.quote('./' + d + '/*')}" for d in sorted(skip_top))
        script = (f"cd {dest} && find . -type f ! -path './.lumy/*' ! -path './.git/*'{protect} | sed 's#^\\./##' "
                  f"| sort > /tmp/.lumy-have.$$ && sort > /tmp/.lumy-keep.$$ && "
                  f"comm -23 /tmp/.lumy-have.$$ /tmp/.lumy-keep.$$ | while IFS= read -r f; do rm -f -- \"$f\"; done; "
                  f"rm -f /tmp/.lumy-have.$$ /tmp/.lumy-keep.$$")
        self.run(script, input=(keep + "\n").encode())

    def _tar_up(self, root, dest_rel, files, excl, skip_top=()):
        """Without rsync: stream a tar of what changed since the last sync here (never deletes)."""
        import gzip
        import json
        import secrets
        import tarfile
        import time
        if files is None:
            files = walk_files(root, excl, skip_top)
        else:
            files = [f for f in files if not _excluded(f, excl)]
        dest = self._expr(dest_rel)
        state = cache_dir() / "sync" / f"{self.remote.name}-{_digest(f'{self.remote.host}:{dest}')}.json"
        old = json.loads(state.read_text()) if state.is_file() else {}
        have = self.run(f"cat {dest}/.lumy/sync-token 2>/dev/null || true", capture=True,
                        check=False).stdout.decode(errors="replace").strip()
        sent = old.get("files", {}) if old.get("token") and have == old["token"] else {}
        stats = {}
        for f in files:
            try:
                st = os.lstat(root / f)
            except OSError:
                continue
            stats[f] = [st.st_size, st.st_mtime_ns]
        todo = [f for f in stats if sent.get(f) != stats[f]]
        if todo:
            total = sum(stats[f][0] for f in todo)
            print(f"lumy: sending {len(todo)} changed file(s), {_human(total)} (no rsync here: tar)",
                  file=sys.stderr, flush=True)
            proc = subprocess.Popen(self.ssh_argv(f"mkdir -p {dest} && tar xzf - -C {dest}"), stdin=subprocess.PIPE,
                                    stderr=subprocess.PIPE)
            errs = _drain(proc.stderr)
            done, last = 0, time.monotonic()
            try:
                with gzip.GzipFile(fileobj=proc.stdin, mode="wb", compresslevel=1) as gz, \
                        tarfile.open(fileobj=gz, mode="w|", format=tarfile.GNU_FORMAT) as tar:
                    for f in todo:
                        try:
                            tar.add(root / f, arcname=f, recursive=False)
                        except OSError as e:
                            print(f"lumy: skipped {f}: {e.strerror}", file=sys.stderr)
                        done += stats[f][0]
                        if time.monotonic() - last > 5:
                            print(f"lumy: sent {_human(done)} of {_human(total)}", file=sys.stderr, flush=True)
                            last = time.monotonic()
                proc.stdin.close()
            except BrokenPipeError:
                pass
            if proc.wait() != 0:
                errs.join(5)
                raise TransportError(self._copy_failed(proc.returncode, errs.lines))
        token = secrets.token_hex(8)
        self.run(f"mkdir -p {dest}/.lumy && printf %s {token} > {dest}/.lumy/sync-token")
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"token": token, "files": stats}))

    def sync_down(self, src_rel, local):
        local.parent.mkdir(parents=True, exist_ok=True)
        if not shutil.which("rsync"):
            raise TransportError("pulling files needs rsync on this machine")
        argv = ["rsync", "-az", "-e", self._rsync_e(), "--", self._remote_path(src_rel), str(local)]
        p = subprocess.run(argv, check=False, stdin=subprocess.DEVNULL)
        if p.returncode != 0:
            raise TransportError(f"rsync from {self.remote.name} failed (exit {p.returncode})")

    def _remote_has(self, tool: str) -> bool:
        p = self.run(f"command -v {shlex.quote(tool)} >/dev/null", capture=True, check=False)
        return p.returncode == 0


def _stdin(input: bytes | None, inherit: bool) -> dict:
    if input is not None:
        return {"input": input}
    return {} if inherit else {"stdin": subprocess.DEVNULL}


def _capture(capture: bool, stdout_only: bool) -> dict:
    if capture:
        return {"capture_output": True}
    if stdout_only:
        return {"stdout": subprocess.PIPE}
    return {}


class _drain:
    """Read a pipe in the background (so the other side never blocks on it); keep its lines."""

    def __init__(self, pipe):
        import threading
        self.lines: list[str] = []
        self._t = threading.Thread(target=self._read, args=(pipe,), daemon=True)
        self._t.start()

    def _read(self, pipe):
        for raw in pipe:
            self.lines.append(raw.decode(errors="replace").rstrip())

    def join(self, timeout: float) -> None:
        self._t.join(timeout)


def _digest(s: str) -> str:
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n / 1024:.1f} GB" if n >= 1024 else f"{n:.1f} MB"


def lumy_config_rel(root: Path) -> str | None:
    """lumy's own config (device keys) relative to root, if the project contains it."""
    from .remotes import store_path
    try:
        return store_path().parent.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def walk_files(root: Path, excl, skip_top=()) -> list[str]:
    """Files under root, pruning excluded folders instead of walking into them."""
    out, own = [], lumy_config_rel(root)
    for d, dirs, names in os.walk(root):
        rel = Path(d).relative_to(root)
        keep = []
        for n in dirs:
            r = (rel / n).as_posix()
            if _excluded(r, excl) or (rel == Path(".") and n in skip_top) or r == own:
                continue
            if os.path.islink(os.path.join(d, n)):
                out.append(r)                      # the link itself, not what it points to
            else:
                keep.append(n)
        dirs[:] = keep
        out += [(rel / n).as_posix() for n in names if not _excluded((rel / n).as_posix(), excl)]
    return sorted(out)


def _skipped(rel: str, skip_top) -> bool:
    parts = Path(rel).parts
    return len(parts) > 1 and parts[0] in skip_top


def _excluded(rel: str, patterns) -> bool:
    from fnmatch import fnmatch
    parts = Path(rel).parts
    return any(fnmatch(part, pat) for part in parts for pat in patterns)


def _fail_msg(p: subprocess.CompletedProcess) -> str:
    err = (p.stderr or b"").decode(errors="replace").strip() if p.stderr is not None else ""
    return f"remote command failed (exit {p.returncode})" + (f": {err[-2000:]}" if err else "")


def connect(remote: Remote) -> Transport:
    return LocalTransport(remote) if remote.is_local else SshTransport(remote)


def isatty() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()
