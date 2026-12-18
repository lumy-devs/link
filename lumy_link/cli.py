"""lumy: remote development and compute over plain SSH.

    lumy remote add NAME USER@HOST [--port --identity --jump --runtime --gpus --workdir -o K=V] [--default]
    lumy remote ls | rm NAME | default NAME | check [NAME] | ssh-config
    lumy link add USER@HOST | ls | edit NAME | devices NAME | revoke NAME ID | rm NAME   (see link_cli.py)
    lumy share PORT [--as P] [-r REMOTE] [--background]
    lumy up      [PATH] [-r REMOTE] [--spec KIND] [-p PORT] [-e K=V] [--gpus --cpus --memory] [--trust] [--no-shell]
    lumy shell   [PATH] [-r REMOTE]                open a shell in the env (no sync)
    lumy run     [-r REMOTE] [-d] [--pull PATH] -- CMD ...
    lumy jobs    [-r REMOTE] | logs JOB [-f]
    lumy pull    PATH ...                          copy files back from the remote workspace
    lumy ports   [-r REMOTE]                       container port -> remote loopback port
    lumy folders [--show | --all | --skip F | --sync F]  which top-level folders sync (checkboxes)
    lumy code    [PATH] [--stop] [-r REMOTE]       VS Code in the browser, in the env, over the link
    lumy -C DIR COMMAND ...                        any command as if started in DIR
    lumy status  [-r REMOTE] [--all]
    lumy down    [-r REMOTE] [--rm | --purge]
    lumy tunnel open [REMOTE] [-L SPEC ...] [-R SPEC] [-D PORT] [--project] [--bind ADDR]
                     [--background --name N]
    lumy tunnel ls | stop NAME|--all
    eval "$(lumy activate [-r REMOTE])"            python/pip/uv/pytest/... now run remotely; `deactivate`
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import os
import re
import secrets
import shlex
import shutil
import sys
import tarfile
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path, PurePosixPath

from . import checklist, engine, envspec, folders, link_cli, project, remotes, transport, tunnel, vscode

ERRORS = (remotes.RemoteError, transport.TransportError, envspec.SpecError, engine.EngineError,
          project.ProjectError, tunnel.TunnelError, vscode.VscodeError)
DEFAULT_ACTIVATE = ("python", "python3", "pip", "uv", "pytest", "ipython", "jupyter")

OVERVIEW = """\
which command for what:
  link     pair this device with a machine, once: its own key there, pinned host key,
           what it may do (compute, sharing)              lumy link add me@gpu.example.org
  remote   the machines lumy knows: list, default, check; `remote add` for one
           reached with your own ssh setup (no per-device limits)
  up       sync the project, build or reuse its env, open a shell in it
  run      the same, but one command (-d: as a job)       lumy run -- python train.py
  code     the same, with VS Code in the browser          lumy code
  shell    a shell in the env as it is: no sync, no build
  tunnel   only port forwards, no project                 lumy tunnel open gpu -L 8888
  share    one port of this device on the machine         lumy share 3000

examples:
  lumy link add me@inner.example.org --via me@login.example.org   only reachable via a login node
  lumy up ~/src/thesis                another project, no cd
  lumy code ~/src/thesis/paper        VS Code opened at a subfolder
  lumy run -C ~/src/thesis -r gpu -- pytest -x
  lumy up gpu:~/thesis           a folder that lives on the remote: used as is, no sync
  lumy code :~/thesis                 the same on the default remote
  lumy up --remote-path ~/thesis      sync this project into that folder there
  lumy tunnel open gpu -L 15432:db:5432 --background
"""


@contextlib.contextmanager
def _progress(msg: str, every: float = 30.0):
    """Say what's happening, and keep saying so while it takes long."""
    _say(msg + " ...")
    t0, done = time.monotonic(), threading.Event()

    def beat():
        while not done.wait(every):
            _say(f"still {msg[:1].lower() + msg[1:]} ({int(time.monotonic() - t0)}s)")
    threading.Thread(target=beat, daemon=True).start()
    try:
        yield
    finally:
        done.set()


def _say(msg: str) -> None:
    print(f"lumy: {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------ remotes

def cmd_remote_add(a) -> int:
    st = remotes.Store.load()
    if a.name == "local":
        raise remotes.RemoteError("'local' is built in")
    r = remotes.Remote(name=a.name, host=a.host, port=a.port, identity=a.identity, jump=a.jump, via=a.via,
                       runtime=a.runtime, gpus=a.gpus, workdir=a.workdir, ssh_options=a.ssh_option or [],
                       kex=a.kex)
    if a.workdir == "local":
        r.workdir = local_disk(transport.connect(r.validate()))
    st.remotes[a.name] = r.validate()
    if a.default or not st.default:
        st.default = a.name
    st.save()
    print(f"saved {a.name} -> {a.host} in {st.path}" + (" (default)" if st.default == a.name else ""))
    print(f"next: lumy remote check {a.name}")
    return 0


def cmd_remote_ls(a) -> int:
    st = remotes.Store.load()
    for r in [*st.remotes.values(), remotes.LOCAL]:
        mark = "*" if r.name == st.default else " "
        where = r.host or "(this machine)"
        extra = f" via {r.via or r.jump}" if (r.via or r.jump) else ""
        linked = (f"  linked: compute {'on' if r.link['compute'] else 'off'}, "
                  f"sharing {'on' if r.link['share'] else 'off'}") if r.link else ""
        kex = f" kex={r.kex}" if not r.is_local else ""
        print(f"{mark} {r.name:<12} {where}{extra}  runtime={r.runtime} gpus={r.gpus}{kex}{linked}")
    return 0


def cmd_remote_rm(a) -> int:
    st = remotes.Store.load()
    if a.name not in st.remotes:
        raise remotes.RemoteError(f"no remote {a.name!r}")
    del st.remotes[a.name]
    if st.default == a.name:
        st.default = None
    st.save()
    print(f"removed {a.name}")
    return 0


def cmd_remote_default(a) -> int:
    st = remotes.Store.load()
    st.get(a.name)
    st.default = a.name
    st.save()
    print(f"default remote: {a.name}")
    return 0


def _probe(t: transport.Transport, fresh: bool = False) -> dict[str, str]:
    """Probe the remote; cached for 10 minutes per remote."""
    import json
    f = transport.cache_dir() / f"probe-{t.remote.name}.json"
    if not fresh and f.is_file() and time.time() - f.stat().st_mtime < 600:
        return json.loads(f.read_text())
    hop = f" through {t.remote.via}" if t.remote.via else (f" through {t.remote.jump}" if t.remote.jump else "")
    with _progress(f"connecting to {t.remote.name}{hop}"):
        p = t.run(engine.PROBE, capture=True)
    data = engine.parse_probe(p.stdout.decode(errors="replace"))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data))
    return data


def cmd_remote_check(a) -> int:
    r = remotes.Store.load().get(a.name)
    t = transport.connect(r)
    p = _probe(t, fresh=True)
    rt = engine.resolve_runtime(r.runtime, p)
    print(f"{r.name}: {p.get('os')} {p.get('arch')}, {p.get('cpus')} CPUs, {p.get('mem_mb')} MB RAM, "
          f"{p.get('disk_free')} free in $HOME")
    why = ("  (no usable docker/podman: uv/conda/pip run directly on the host)"
           if rt == "host" and r.runtime == "auto" else "")
    print(f"  runtime: {rt}{why}")
    for k in ("docker", "podman"):
        if p.get(k) == "yes":
            print(f"  {k}: {p.get(k + '_access')}")
    have = [k for k in ("uv", "micromamba", "mamba", "conda", "rsync", "git", "devcontainer", "python3")
            if p.get(k) == "yes"]
    print(f"  tools: {', '.join(have) or 'none'}")
    print(f"  gpus: {p.get('gpus') or 'none'}")
    if not r.is_local:
        k = t.negotiated_kex()
        if not k:
            print("  key exchange: unknown")
        elif transport.is_pq(k):
            print(f"  key exchange: {k} (post-quantum hybrid)")
        else:
            print(f"  key exchange: {k} (classic: traffic recorded now could be decrypted by a future "
                  f"quantum computer; the server needs OpenSSH 9.0+ for lumy remote kex {r.name} pq)")
    if p.get("rsync") != "yes":
        print("  note: no rsync on the remote; syncing falls back to tar (slower, never deletes)")
    return 0


def cmd_remote_kex(a) -> int:
    st = remotes.Store.load()
    r = st.get(a.name)
    if r.is_local:
        raise remotes.RemoteError("'local' doesn't use SSH")
    if a.mode is None:
        print(f"{r.name}: kex={r.kex}")
        return 0
    r.kex = a.mode
    st.remotes[r.name] = r.validate()
    st.save()
    from .link import close_master
    close_master(r)              # the shared connection was negotiated the old way
    print(f"{r.name}: kex={r.kex}; check with: lumy remote check {r.name}")
    return 0


def local_disk(t) -> str:
    """This user's private folder on the remote's local disk (same as for podman images)."""
    uid = _probe(t).get("uid", "")
    if not uid.isdigit():
        raise remotes.RemoteError(f"could not read your user id on {t.remote.name}")
    return f"/var/tmp/lumy-{uid}"


def cmd_remote_workdir(a) -> int:
    st = remotes.Store.load()
    r = st.get(a.name)
    if r.is_local:
        raise remotes.RemoteError("'local' runs projects in place")
    if a.path is None:
        print(f"{r.name}: workdir={r.workdir}")
        return 0
    path = a.path.removeprefix("~/")
    if path == "local":
        path = local_disk(transport.connect(r))
    r.workdir = path
    st.remotes[r.name] = r.validate()
    st.save()
    print(f"{r.name}: lumy's copies now go to {path}/work on {r.name}")
    if path.startswith(("/tmp/", "/var/tmp/")):
        _say("that's local to that one machine, and may be cleared (e.g. on reboot): lumy syncs again, "
             "but `lumy pull` results you want to keep")
    return 0


def cmd_remote_ssh_config(a) -> int:
    """Host blocks for ~/.ssh/config, so VS Code / JetBrains / plain ssh reach the same remotes."""
    st = remotes.Store.load()
    for r in st.remotes.values():
        user, _, host = r.host.rpartition("@")
        print(f"Host lumy-{r.name}")
        print(f"    HostName {host}")
        if user:
            print(f"    User {user}")
        if r.port:
            print(f"    Port {r.port}")
        if r.identity:
            print(f"    IdentityFile {r.identity}\n    IdentitiesOnly yes")
        if r.jump:
            print(f"    ProxyJump {r.jump}")
        if r.via:
            print(f"    ProxyJump lumy-{r.via}")
        if r.kex != "classic" and transport.local_pq_kex():
            print(f"    KexAlgorithms {'^' if r.kex == 'prefer' else ''}{','.join(transport.local_pq_kex())}")
        for o in r.ssh_options:
            k, _, v = o.partition("=")
            print(f"    {k} {v}")
        print("    ServerAliveInterval 30\n")
    return 0


# ------------------------------------------------------------ environments

SPEC_FILES = (".devcontainer", ".devcontainer.json", "pyproject.toml", "uv.lock", ".python-version",
              "environment.yml", "environment.yaml", "requirements.txt", "Dockerfile", ".lumy/dev.yaml")
REMOTE_TARGET_CMDS = ("up", "code", "shell", "run", "jobs", "logs", "ports", "status", "down")


def _fetch_spec(t, folder: str) -> Path:
    """A local stand-in for a project that lives on the remote: only its environment files."""
    p = t.run(f"cd {transport.remote_dir_expr(folder)} 2>/dev/null || exit 3; set --; "
              f"for f in {' '.join(SPEC_FILES)}; do [ -e \"$f\" ] && set -- \"$@\" \"$f\"; done; "
              '[ $# -eq 0 ] || tar czf - -- "$@"', check=False, stdout_only=True)
    if p.returncode == 3:
        raise project.ProjectError(f"{t.remote.name}:{folder} is not a folder there")
    if p.returncode != 0:
        raise project.ProjectError(f"could not read {t.remote.name}:{folder} (exit {p.returncode})")
    h = hashlib.sha256(f"{t.remote.host}:{folder}".encode()).hexdigest()[:10]
    base = transport.cache_dir() / "remote-projects" / f"{t.remote.name}-{h}"
    shutil.rmtree(base, ignore_errors=True)
    root = base / (PurePosixPath(folder).name.lstrip(".") or "home")
    root.mkdir(parents=True)
    if p.stdout:
        with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:gz") as tar:
            tar.extractall(root, filter="data")
    return root


def _open(a, need_compute: bool = True):
    """(project, remote, transport); REMOTE:PATH opens a folder on the remote, --remote-path places a local one."""
    st = remotes.Store.load()
    target = getattr(a, "remote_target", None)
    if target:
        remote = st.get(a.remote)
        if remote.is_local:
            raise project.ProjectError("REMOTE:PATH needs an SSH remote")
        remote = _need_compute(remote) if need_compute else remote
        t = transport.connect(remote)
        t.at = target
        with _progress(f"reading {remote.name}:{target}"):
            root = _fetch_spec(t, target)
        proj = replace(project.load(root), identity=f"{remote.host}:{target}",
                       remote_only=True)
        return proj, remote, t
    proj = project.load(Path(a.root) if a.root else None)
    remote = st.get(a.remote, proj.config.get("remote"))
    remote = _need_compute(remote) if need_compute else remote
    t = transport.connect(remote)
    at = getattr(a, "remote_path", None) or proj.config.get("remote_path")
    if at and not remote.is_local:
        at = f"{local_disk(t)}/work/{proj.name}" if str(at) == "local" else str(at)
        t.at = transport.remote_folder(at)
    return proj, remote, t


def _context(a, need_cmd: bool = False):
    proj, remote, t = _open(a)
    cfg = proj.config
    spec = envspec.detect(proj.root, a.spec or cfg.get("spec"), python=a.python or cfg.get("python"),
                          apt=cfg.get("apt"))
    for w in (envspec.check_devcontainer(spec, a.trust) if spec.kind == "devcontainer" else []):
        _say(f"warning: {w}")
    env = dict(cfg.get("env") or {})
    for kv in a.env or []:
        k, sep, v = kv.partition("=")
        if not sep:
            v = os.environ.get(k, "")
        env[k] = v
    ports = [int(p) for p in (cfg.get("ports") or [])] + [int(p) for p in a.port or []]
    if spec.kind == "devcontainer":
        ports += [p for p in (spec.devcontainer or {}).get("forwardPorts") or [] if isinstance(p, int)]
    gpus = a.gpus or cfg.get("gpus") or remote.gpus
    opts = engine.Options(ports=sorted(set(ports)), env=env, gpus=gpus,
                          cpus=a.cpus or cfg.get("cpus"), memory=a.memory or cfg.get("memory"),
                          trust=a.trust).validate()
    probe = _probe(t)
    rt = engine.resolve_runtime(remote.runtime, probe)
    return proj, remote, t, spec, opts, rt, probe


def _launch(proj, spec) -> str:
    return engine.layout(spec, proj.root.name, proj.config.get("folder"))[1]


def pick_folders(proj, spec) -> bool:
    """Checkboxes for the project's top-level folders (all on unless you untick).
    Returns False if cancelled."""
    names = folders.top_level(proj.root)
    if not names:
        print("no folders in this project; its files are always synced")
        return True
    need = folders.required(spec, _launch(proj, spec))
    skip = folders.load_skip(proj.name)
    res = checklist.checklist(f"Folders of {proj.root.name} to sync (new folders are synced too):", names,
                              [n not in skip for n in names], [n in need for n in names])
    if res is None:
        print("cancelled; selection unchanged")
        return False
    # Keep skips for folders not present right now (e.g. not checked out yet).
    new_skip = {n for n, on in zip(names, res, strict=True) if not on} | (skip - set(names))
    f = folders.save_skip(proj.name, new_skip)
    print(f"syncing {len(names) - len(new_skip & set(names))}/{len(names)} folders"
          + (f"; skipping {', '.join(sorted(new_skip & set(names)))}" if new_skip & set(names) else "")
          + f"  ({f})")
    return True


def _sync(proj, t, a, spec) -> None:
    if t.remote.is_local or proj.remote_only or getattr(a, "no_sync", False):
        return
    if getattr(a, "pick", False) and not pick_folders(proj, spec):
        raise SystemExit(1)
    excl = list(proj.config.get("sync_exclude") or [])
    skip = folders.effective_skip(proj.name, spec, _launch(proj, spec))
    started = time.monotonic()
    with _progress(f"syncing {proj.root.name} to {t.remote.name}"):
        t.sync_up(proj.root, t.dest(proj.name), excludes=excl, delete=getattr(a, "delete", False),
                  skip_top=skip)
    _say(f"synced {proj.root.name} -> {t.remote.name}{':' + t.at if t.at else ''} "
         f"({time.monotonic() - started:.1f}s)"
         + (f", not syncing {', '.join(sorted(skip))} (lumy folders)" if skip else ""))


def _request(proj, t, spec, opts, rt, probe, *, command, cwd_rel="", tty=False, detach_id=None):
    launch = _launch(proj, spec)
    return engine.Request(
        project=proj.name, project_dir_name=proj.root.name, workspace=t.workspace(proj.name, proj.root),
        spec=spec, opts=opts, runtime=rt, images=t.remote.images, command=command,
        cwd_rel=engine.start_dir(launch, cwd_rel), launch_rel=launch,
        tty=tty, detach_id=detach_id,
        use_devcontainer_cli=spec.kind == "devcontainer" and probe.get("devcontainer") == "yes",
        fixed_ports=t.remote.is_local)


def _forwards(t, ports: dict[int, int]) -> tuple[str, ...]:
    """localhost:<container port> -> remote loopback port it is published on."""
    if t.remote.is_local:
        return ()
    out = []
    for c, r in sorted(ports.items()):
        if _port_free(c):
            out.append(f"127.0.0.1:{c}:127.0.0.1:{r}")
        elif c == vscode.CONTAINER_PORT:
            pass    # VS Code has its own tunnel (lumy code), which is probably what holds it
        else:
            _say(f"localhost:{c} is in use here; not forwarding it "
                 f"(try: lumy tunnel open {t.remote.name} -L OTHER:{r})")
    return tuple(out)


def _port_free(port: int) -> bool:
    import socket
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _execute(t, req, *, forward: bool = True) -> int:
    """Make sure the env is up, then run req.command (or a shell) in it."""
    if not engine.two_phase(req):
        ports = {p: p for p in req.opts.ports}
        fw = _forwards(t, ports) if forward else ()
        if fw:
            _say("forwarding " + ", ".join("localhost:" + f.split(":")[1] for f in fw))
        _say(f"preparing the environment on {t.remote.name} ...")
        return t.run(engine.ensure_and_exec(req), tty=req.tty, check=False, forwards=fw,
                     stdin=not req.detach_id).returncode
    with _progress(f"preparing the environment on {t.remote.name}"):
        p = t.run(engine.ensure_script(req), check=False, stdout_only=True)
    if p.returncode != 0:
        return p.returncode
    ports = engine.parse_ports(p.stdout.decode(errors="replace"))
    fw = _forwards(t, ports) if forward else ()
    if fw:
        _say("forwarding " + ", ".join("localhost:" + f.split(":")[1] for f in fw))
    elif ports and t.remote.is_local:
        _say("ports: " + ", ".join(f"localhost:{c}" for c in sorted(ports)))
    return t.run(engine.exec_script(req), tty=req.tty, check=False, forwards=fw,
                 stdin=not req.detach_id).returncode


def cmd_up(a, *, sync: bool = True) -> int:
    proj, remote, t, spec, opts, rt, probe = _context(a)
    code = getattr(a, "code", False)
    if code:
        _code_port(opts, rt)
    _say(f"{proj.name} on {remote.name}: {spec.kind} env, runtime {rt}"
         + (f", image {engine.image_id(spec, remote.images)}" if rt != "host" else ""))
    if sync:
        _sync(proj, t, a, spec)
    if code:
        rc = start_code(a, proj, t, spec, opts, rt, probe)
        if rc != 0:
            return rc
    shell = not getattr(a, "no_shell", False)
    req = _request(proj, t, spec, opts, rt, probe, command=None if shell else ["true"],
                   cwd_rel=proj.rel(Path.cwd()), tty=shell and transport.isatty())
    rc = _execute(t, req, forward=shell)
    if not shell and rc == 0:
        _say("ready. `lumy shell` to enter, `lumy run -- CMD` to run, "
             "`eval \"$(lumy activate)\"` to make python/pip/... remote")
    return rc


# ---------------------------------------------------------------- VS Code

def _code_port(opts, rt) -> None:
    if rt != "host":   # the container publishes it on the remote's loopback
        opts.ports = sorted(set(opts.ports) | {vscode.CONTAINER_PORT})


def _wait_http(port: int, timeout: float = 20.0) -> bool:
    """True once VS Code answers through the tunnel (403 without a token is an answer)."""
    import urllib.error
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            opener.open(f"http://127.0.0.1:{port}/", timeout=3).close()
            return True
        except urllib.error.HTTPError:
            return True
        except OSError:
            time.sleep(0.3)
    return False


def _free_port(preferred: list[int]) -> int:
    import socket
    for p in preferred:
        if p and _port_free(p):
            return p
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_code(a, proj, t, spec, opts, rt, probe) -> int:
    """Start VS Code (serve-web) in the env, tunnel it here, print/open the URL."""
    if rt != "host" and spec.kind == "devcontainer" and probe.get("devcontainer") == "yes":
        raise vscode.VscodeError("this remote hands devcontainers to the devcontainer CLI, "
                                 "which lumy code can't publish a port through yet")
    vscode.ensure_license(getattr(a, "accept_license", False))
    with _progress(f"checking VS Code on {t.remote.name}"):
        t.run(vscode.install_script(t.workspace(proj.name, proj.root)))
    token = vscode.token_for(proj.name)
    launch = _launch(proj, spec)
    if getattr(a, "explicit_dir", False):
        launch = engine.start_dir(launch, proj.rel(Path.cwd()))
    if rt == "host":
        bind, port = "127.0.0.1", 0
    else:
        bind, port = "0.0.0.0", vscode.CONTAINER_PORT
        _code_port(opts, rt)
    req = _request(proj, t, spec, opts, rt, probe, command=["sh", "-c", vscode.serve_script(bind, port, launch)])
    if engine.two_phase(req):
        with _progress(f"preparing the environment on {t.remote.name}"):
            p = t.run(engine.ensure_script(req), check=False, stdout_only=True)
        if p.returncode != 0:
            return p.returncode
        published = engine.parse_ports(p.stdout.decode(errors="replace")).get(port)
        if not published:
            raise vscode.VscodeError(f"the container does not publish port {port}")
        with _progress("starting VS Code"):
            p = t.run(engine.exec_script(req), check=False, stdout_only=True, input=token.encode())
    else:
        with _progress("starting VS Code"):
            p = t.run(engine.ensure_and_exec(req), check=False, stdout_only=True, input=token.encode())
    if p.returncode != 0:
        return p.returncode
    listening = vscode.parse_port(p.stdout.decode(errors="replace"))
    remote_port = listening if rt == "host" else published

    if t.remote.is_local:
        local = remote_port
    else:
        name = vscode.tunnel_name(proj.name)
        st = vscode.load_state(proj.name)
        running = {x["name"]: x for x in tunnel.list_tunnels()}.get(name)
        old = running and running["alive"] and len(running["forwards"]) == 1 and running["forwards"][0]
        if old and old.endswith(f":{remote_port}") and not getattr(a, "local_port", None):
            local = int(old.split(":")[0])
        else:
            if running:
                tunnel.stop(name)
            local = _free_port([getattr(a, "local_port", None) or 0, st.get("local_port") or 0,
                                vscode.LOCAL_PORT])
            spec_s = f"{local}:{remote_port}"
            tunnel.start_background(name, t.remote, [tunnel.parse_forward(spec_s)], [spec_s])
            st["local_port"] = local
            vscode.save_state(proj.name, st)
        with _progress("waiting for VS Code to answer"):
            answered = _wait_http(local)
        if not answered:
            raise vscode.VscodeError(f"VS Code is running on {t.remote.name}, but the tunnel to it isn't "
                                     f"answering; see lumy tunnel ls")
    link = vscode.url(local, token)
    _say(f"VS Code for {proj.root.name} on {t.remote.name}, in {launch or 'the project root'}:")
    print(link, flush=True)
    _say("(the link holds this project's token; the first visit fetches the VS Code server, "
         "`lumy code --stop` stops it)")
    if getattr(a, "open", True) and sys.stdout.isatty():
        import webbrowser
        webbrowser.open(link)
    return 0


def cmd_code(a) -> int:
    proj, _remote, t, spec, opts, rt, probe = _context(a)
    if a.stop:
        stopped = tunnel.stop(vscode.tunnel_name(proj.name))
        ws = t.workspace(proj.name, proj.root)
        if rt == "host":
            t.run(f"LUMY_WORKSPACE={ws}\n" + vscode.stop_script(), check=False)
        else:
            mount = engine.container_workspace(spec, proj.root.name)
            user = engine._dc_user(spec)
            t.run(f"{rt} exec -e LUMY_WORKSPACE={shlex.quote(mount)} "
                  + (f"-u {shlex.quote(user)} " if user else "")
                  + f"{shlex.quote(f'lumy-{proj.name}')} sh -c {shlex.quote(vscode.stop_script())} "
                  "|| echo 'lumy: the environment is not running' >&2", check=False)
        if stopped:
            _say("closed the tunnel")
        return 0
    _code_port(opts, rt)
    _sync(proj, t, a, spec)
    return start_code(a, proj, t, spec, opts, rt, probe)


def cmd_shell(a) -> int:
    a.no_shell = False
    return cmd_up(a, sync=False)


def _job_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def cmd_run(a) -> int:
    cmd = list(a.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise engine.EngineError("nothing to run: lumy run -- CMD ...")
    proj, _remote, t, spec, opts, rt, probe = _context(a)
    _sync(proj, t, a, spec)
    jid = _job_id() if a.detach else None
    req = _request(proj, t, spec, opts, rt, probe, command=cmd, cwd_rel=proj.rel(Path.cwd()),
                   tty=transport.isatty() and not a.detach, detach_id=jid)
    rc = _execute(t, req, forward=not a.detach)
    if jid and rc == 0:
        print(jid)
        _say(f"follow with: lumy logs {jid} -f   ports: lumy ports / lumy tunnel open --project")
    for path in a.pull or []:
        _pull(proj, t, path)
    return rc


def _project_ports(proj, remote, t) -> dict[int, int]:
    rt = engine.resolve_runtime(remote.runtime, _probe(t))
    if rt == "host":
        ports = [int(p) for p in proj.config.get("ports") or []]
        return {p: p for p in ports}
    out = t.run(engine.ports_script(rt, proj.name), capture=True, check=False).stdout.decode()
    return engine.parse_ports(out)


def cmd_ports(a) -> int:
    proj, remote, t = _simple(a)
    ports = _project_ports(proj, remote, t)
    for c, r in sorted(ports.items()):
        print(f"{c:<6} -> {remote.name} 127.0.0.1:{r}")
    if not ports:
        print("no published ports (add them with -p PORT, or `ports:` in .lumy/dev.yaml)")
    return 0


def _pull(proj, t, path: str) -> None:
    """Into the project; for a project that lives on the remote, into the current folder."""
    rel = Path(path)
    if rel.is_absolute() and not proj.remote_only:
        rel = rel.resolve().relative_to(proj.root)
    if rel.is_absolute() or ".." in rel.parts:
        raise project.ProjectError(f"{path}: must be inside the project")
    if t.remote.is_local:
        return
    t.sync_down(f"{t.dest(proj.name)}/{rel.as_posix()}",
                (Path.cwd() if proj.remote_only else proj.root) / rel.parent)
    _say(f"pulled {rel}")


def cmd_folders(a) -> int:
    proj = project.load(Path(a.root) if a.root else None)
    spec = envspec.detect(proj.root, a.spec or proj.config.get("spec"))
    names = folders.top_level(proj.root)
    need = folders.required(spec, _launch(proj, spec))
    if a.all or a.skip or a.include:
        skip = set() if a.all else folders.load_skip(proj.name)
        for f in a.skip or []:
            f = engine.clean_rel(f)
            if "/" in f or not f:
                raise project.ProjectError(f"{f!r}: give a top-level folder (sync_exclude in "
                                           ".lumy/dev.yaml takes deeper patterns)")
            if f in need:
                raise project.ProjectError(f"{f} is needed by the environment and is always synced")
            skip.add(f)
        skip -= set(a.include or [])
        folders.save_skip(proj.name, skip)
    elif not a.show:
        return 0 if pick_folders(proj, spec) else 1
    skip = folders.effective_skip(proj.name, spec, _launch(proj, spec))
    for n in names:
        state = "needed" if n in need else ("skip" if n in skip else "sync")
        print(f"  [{' ' if state == 'skip' else 'x'}] {n}{'  (needed)' if state == 'needed' else ''}")
    launch = _launch(proj, spec)
    print(f"launch folder: {launch or '(project root)'}")
    return 0


def cmd_pull(a) -> int:
    proj, _, t = _open(a, need_compute=False)
    for path in a.paths:
        _pull(proj, t, path)
    return 0


def _need_compute(remote: remotes.Remote) -> remotes.Remote:
    """Say so plainly instead of letting the server's forced command refuse."""
    if not remote.may_compute:
        raise remotes.RemoteError(f"compute is off for this device on {remote.name} "
                                  f"(turn it on: lumy link edit {remote.name})")
    return remote


def _simple(a):
    return _open(a)


def cmd_jobs(a) -> int:
    proj, _, t = _simple(a)
    out = t.run(engine.jobs_script(t.workspace(proj.name, proj.root)), capture=True).stdout.decode()
    print(out.rstrip() or "no jobs")
    return 0


def cmd_logs(a) -> int:
    proj, _, t = _simple(a)
    return t.run(engine.logs_script(t.workspace(proj.name, proj.root), a.job, a.follow), check=False).returncode


def cmd_status(a) -> int:
    proj, remote, t = _simple(a)
    rt = engine.resolve_runtime(remote.runtime, _probe(t))
    print(f"remote {remote.name} ({rt}); this project: lumy-{proj.name}")
    out = t.run(engine.status_script(rt, None if a.all else proj.name), capture=True, check=False)
    print(out.stdout.decode().rstrip() or "  no containers")
    return 0


def cmd_down(a) -> int:
    proj, remote, t = _simple(a)
    rt = engine.resolve_runtime(remote.runtime, _probe(t))
    if a.purge and remote.is_local:
        raise engine.EngineError("--purge would delete the project itself on 'local'; use --rm")
    t.run(engine.down_script(rt, proj.name, t.workspace(proj.name, proj.root), remove=a.rm, purge=a.purge))
    print("purged" if a.purge else "removed" if a.rm else "stopped", f"lumy-{proj.name} on {remote.name}")
    return 0


# ------------------------------------------------------------------ tunnels

def cmd_tunnel_open(a) -> int:
    remote = remotes.Store.load().get(a.remote_name)
    if remote.is_local:
        raise tunnel.TunnelError("tunnels need an SSH remote")
    if (a.reverse or []) and not remote.may_share:
        raise remotes.RemoteError(f"device sharing is off for this device on {remote.name} "
                                  f"(lumy link edit {remote.name}); -L tunnels still work")
    if a.project:
        _need_compute(remote)
    specs = [*(a.local or []), *(f"R:{s}" for s in a.reverse or []), *(f"D:{s}" for s in a.socks or [])]
    if a.project:
        proj = project.load(Path(a.root) if a.root else None)
        specs += [f"{c}:{r}" for c, r in sorted(_project_ports(proj, remote, transport.connect(remote)).items())]
    if not specs:
        raise tunnel.TunnelError("nothing to forward: give -L PORT, -R PORT or -D PORT")
    fwd = [tunnel.parse_forward(s, a.bind) for s in specs]
    if a.bind not in ("127.0.0.1", "localhost", "::1"):
        _say(f"warning: binding {a.bind}: other devices on that network can use this tunnel")
    if a.background:
        info = tunnel.start_background(a.name or remote.name, remote, fwd, specs)
        print(f"tunnel {info['name']} running (pid {info['pid']}): {', '.join(specs)}")
        return 0
    _say(f"tunnel to {remote.name}: {', '.join(arg for _, arg in fwd)} (Ctrl-C to stop)")
    return tunnel.run_forever(tunnel.tunnel_argv(remote, fwd))


def cmd_tunnel_ls(a) -> int:
    ts = tunnel.list_tunnels()
    for t in ts:
        state = "up" if t["alive"] else "dead"
        print(f"{t['name']:<14} {state:<5} pid {t['pid']:<7} {t['remote']:<10} {', '.join(t['forwards'])}")
    if not ts:
        print("no tunnels")
    return 0


def cmd_tunnel_stop(a) -> int:
    names = [t["name"] for t in tunnel.list_tunnels()] if a.all else [a.name]
    if not a.all and not a.name:
        raise tunnel.TunnelError("lumy tunnel stop NAME (or --all)")
    for n in names:
        print(("stopped " if tunnel.stop(n) else "no tunnel ") + n)
    return 0


# ----------------------------------------------------------------- activate

def activate_script(remote: str, root: Path, commands: list[str], python: str) -> str:
    """Shell code (bash/zsh) that makes `commands` run in the remote env, like a venv."""
    Q = shlex.quote
    for c in commands:
        if not c.replace("_", "").isalnum() or c[0].isdigit():
            raise engine.EngineError(f"can't wrap {c!r}: use plain command names")
    base = f"{Q(python)} -m lumy_link.cli run --remote {Q(remote)} --root {Q(str(root))} --"
    lines = [
        "# generated by `lumy activate`; undo with `deactivate`",
        'if [ -n "${LUMY_ACTIVE-}" ]; then deactivate 2>/dev/null || true; fi',
        f"LUMY_ACTIVE={Q(remote)}; LUMY_ACTIVE_ROOT={Q(str(root))}; export LUMY_ACTIVE LUMY_ACTIVE_ROOT",
        '_LUMY_OLD_PS1="${PS1-}"',
        f'PS1="(lumy:{remote}) ${{PS1-}}"',
    ]
    for c in commands:
        lines.append(f'{c}() {{ {base} {c} "$@"; }}')
    lines.append(f"lx() {{ {base} \"$@\"; }}")
    unset = " ".join([*commands, "lx", "deactivate"])
    lines.append('deactivate() { PS1="$_LUMY_OLD_PS1"; unset _LUMY_OLD_PS1 LUMY_ACTIVE LUMY_ACTIVE_ROOT; '
                 f"unset -f {unset}; }}")
    return "\n".join(lines) + "\n"


def cmd_activate(a) -> int:
    proj = project.load(Path(a.root) if a.root else None)
    remote = remotes.Store.load().get(a.remote, proj.config.get("remote"))
    cmds = a.commands.split(",") if a.commands else list(DEFAULT_ACTIVATE)
    sys.stdout.write(activate_script(remote.name, proj.root, cmds, sys.executable))
    return 0


# ------------------------------------------------------------------ parser

def _code_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--local-port", type=int, metavar="PORT",
                   help=f"VS Code's port here (default {vscode.LOCAL_PORT}, or the last one used)")
    p.add_argument("--no-open", dest="open", action="store_false", help="print the link, don't open a browser")
    p.add_argument("--accept-license", action="store_true",
                   help=f"accept the VS Code Server license ({vscode.LICENSE_URL}) without asking")


def _dir_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument("-C", dest="cdir", metavar="DIR",
                   help="work as if started in DIR (like git -C); REMOTE:PATH = that folder on the remote")


def _remote_path_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument("--remote-path", metavar="PATH",
                   help="keep the remote copy in this folder there (~/x or /x) instead of lumy's work dir; "
                        "`local`: that machine's local disk")


def _env_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("-r", "--remote")
    _dir_flag(p)
    _remote_path_flag(p)
    p.add_argument("--root", help="project root (default: git top level / nearest spec)")
    p.add_argument("--spec", choices=envspec.KINDS, help="environment kind (default: detect)")
    p.add_argument("--python", help="Python version for generated images (default: from the project)")
    p.add_argument("-p", "--port", action="append", type=int, help="forward this port (repeatable)")
    p.add_argument("-e", "--env", action="append", help="K=V, or K to pass this shell's value (repeatable)")
    p.add_argument("--gpus", choices=remotes.GPUS)
    p.add_argument("--cpus")
    p.add_argument("--memory", help="e.g. 16g")
    p.add_argument("--trust", action="store_true",
                   help="allow devcontainer.json runArgs/mounts/privileged (they reach the remote host)")
    p.add_argument("--delete", action="store_true",
                   help="delete remote files that are gone locally (git-tracked view)")


def _where(p: argparse.ArgumentParser) -> None:
    p.add_argument("-r", "--remote")
    _dir_flag(p)
    _remote_path_flag(p)
    p.add_argument("--root")


def register(sub) -> None:
    link_cli.register(sub)
    r = sub.add_parser("remote", help="manage remotes (where code runs)").add_subparsers(dest="remote_cmd",
                                                                                       required=True)
    ra = r.add_parser("add")
    ra.add_argument("name")
    ra.add_argument("host", help="user@host or an ~/.ssh/config alias")
    ra.add_argument("--port", type=int)
    ra.add_argument("--identity")
    ra.add_argument("--via", metavar="REMOTE", help="reach it through another remote here (chains)")
    ra.add_argument("--jump", help="ssh -J bastion (your own ssh setup for that hop)")
    ra.add_argument("--runtime", default="auto", choices=remotes.RUNTIMES)
    ra.add_argument("--gpus", default="auto", choices=remotes.GPUS)
    ra.add_argument("--workdir", default=".lumy", help="~-relative or absolute; `local`: its local disk")
    ra.add_argument("-o", "--ssh-option", action="append", help="Key=value (repeatable)")
    ra.add_argument("--default", action="store_true")
    ra.add_argument("--kex", default="pq", choices=remotes.KEX_MODES,
                    help="pq (default): post-quantum hybrid key exchange only; prefer; classic")
    ra.set_defaults(fn=cmd_remote_add)
    rw = r.add_parser("workdir", help="where lumy keeps its copies on that machine")
    rw.add_argument("name")
    rw.add_argument("path", nargs="?", help="~-relative or absolute; `local`: /var/tmp/lumy-<uid> (local disk)")
    rw.set_defaults(fn=cmd_remote_workdir)
    rk = r.add_parser("kex", help="key exchange: pq (post-quantum only), prefer, classic")
    rk.add_argument("name")
    rk.add_argument("mode", nargs="?", choices=remotes.KEX_MODES)
    rk.set_defaults(fn=cmd_remote_kex)
    r.add_parser("ls").set_defaults(fn=cmd_remote_ls)
    rr = r.add_parser("rm")
    rr.add_argument("name")
    rr.set_defaults(fn=cmd_remote_rm)
    rd = r.add_parser("default")
    rd.add_argument("name")
    rd.set_defaults(fn=cmd_remote_default)
    rc = r.add_parser("check")
    rc.add_argument("name", nargs="?")
    rc.set_defaults(fn=cmd_remote_check)
    r.add_parser("ssh-config").set_defaults(fn=cmd_remote_ssh_config)

    path_help = ("project folder, or a folder inside one to start in (default: here); "
                 "REMOTE:PATH or :PATH (default remote) = a folder on the remote, used as it is, no sync")
    up = sub.add_parser("up", help="sync, build/start the env, open a shell")
    up.add_argument("where", nargs="?", metavar="PATH", help=path_help)
    _env_flags(up)
    up.add_argument("--no-shell", action="store_true", help="just get it ready")
    up.add_argument("--no-sync", action="store_true")
    up.add_argument("--pick", action="store_true", help="choose the folders to sync first (checkboxes)")
    up.add_argument("--code", action="store_true", help="also start VS Code in the env (see lumy code)")
    _code_flags(up)
    up.set_defaults(fn=cmd_up)

    co = sub.add_parser("code", help="VS Code in the browser, running in the env, over the lumy link")
    co.add_argument("where", nargs="?", metavar="PATH", help=path_help + "; VS Code opens that folder")
    _env_flags(co)
    co.add_argument("--no-sync", action="store_true")
    co.add_argument("--pick", action="store_true", help="choose the folders to sync first (checkboxes)")
    co.add_argument("--stop", action="store_true", help="stop VS Code and its tunnel")
    _code_flags(co)
    co.set_defaults(fn=cmd_code)

    sh = sub.add_parser("shell", help="shell in the env (no sync)")
    sh.add_argument("where", nargs="?", metavar="PATH", help=path_help)
    _env_flags(sh)
    sh.set_defaults(fn=cmd_shell)

    rn = sub.add_parser("run", help="sync, then run a command in the env")
    _env_flags(rn)
    rn.add_argument("-d", "--detach", action="store_true", help="run as a job; prints its id")
    rn.add_argument("--pull", action="append", help="copy this path back afterwards (repeatable)")
    rn.add_argument("--no-sync", action="store_true")
    rn.add_argument("--pick", action="store_true", help="choose the folders to sync first (checkboxes)")
    rn.add_argument("cmd", nargs=argparse.REMAINDER)
    rn.set_defaults(fn=cmd_run)

    jb = sub.add_parser("jobs", help="list detached runs")
    _where(jb)
    jb.set_defaults(fn=cmd_jobs)
    lg = sub.add_parser("logs", help="show a job's output")
    _where(lg)
    lg.add_argument("job")
    lg.add_argument("-f", "--follow", action="store_true")
    lg.set_defaults(fn=cmd_logs)

    po = sub.add_parser("ports", help="this project's published ports on the remote")
    _where(po)
    po.set_defaults(fn=cmd_ports)

    fo = sub.add_parser("folders", help="choose which top-level folders are synced (checkboxes)")
    fo.add_argument("--root")
    _dir_flag(fo)
    fo.add_argument("--spec", choices=envspec.KINDS)
    fo.add_argument("--show", action="store_true", help="list the current choice, don't ask")
    fo.add_argument("--all", action="store_true", help="sync everything again")
    fo.add_argument("--skip", action="append", metavar="FOLDER", help="don't sync this folder (repeatable)")
    fo.add_argument("--sync", dest="include", action="append", metavar="FOLDER",
                    help="sync this folder again (repeatable)")
    fo.set_defaults(fn=cmd_folders)

    pl = sub.add_parser("pull", help="copy paths back from the remote workspace")
    _where(pl)
    pl.add_argument("paths", nargs="+")
    pl.set_defaults(fn=cmd_pull)

    stt = sub.add_parser("status", help="containers on the remote")
    _where(stt)
    stt.add_argument("--all", action="store_true", help="every lumy project, not just this one")
    stt.set_defaults(fn=cmd_status)

    dn = sub.add_parser("down", help="stop this project's container")
    _where(dn)
    g = dn.add_mutually_exclusive_group()
    g.add_argument("--rm", action="store_true", help="also remove the container and its images")
    g.add_argument("--purge", action="store_true", help="--rm, and delete the remote workspace copy")
    dn.set_defaults(fn=cmd_down)

    tn = sub.add_parser("tunnel", help="port forwards from this device").add_subparsers(dest="tunnel_cmd",
                                                                                        required=True)
    to = tn.add_parser("open")
    to.add_argument("remote_name", nargs="?", metavar="REMOTE")
    to.add_argument("-L", dest="local", action="append", metavar="SPEC", help="8888 | 9000:8888 | 15432:db:5432")
    to.add_argument("-R", dest="reverse", action="append", metavar="SPEC", help="remote port -> this device")
    to.add_argument("-D", dest="socks", action="append", metavar="PORT", help="SOCKS proxy")
    to.add_argument("--bind", default="127.0.0.1", help="local bind address (default 127.0.0.1)")
    to.add_argument("--background", action="store_true")
    to.add_argument("--name", help="name for a background tunnel (default: the remote)")
    to.add_argument("--project", action="store_true",
                    help="also forward this project's published container ports to the same local ports")
    to.add_argument("--root")
    _dir_flag(to)
    to.set_defaults(fn=cmd_tunnel_open)
    tn.add_parser("ls").set_defaults(fn=cmd_tunnel_ls)
    ts = tn.add_parser("stop")
    ts.add_argument("name", nargs="?")
    ts.add_argument("--all", action="store_true")
    ts.set_defaults(fn=cmd_tunnel_stop)

    ac = sub.add_parser("activate", help='print shell code: eval "$(lumy activate)"')
    _where(ac)
    ac.add_argument("--commands", help=f"comma list (default: {','.join(DEFAULT_ACTIVATE)})")
    ac.set_defaults(fn=cmd_activate)


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    p = argparse.ArgumentParser(prog="lumy", description=__doc__.splitlines()[0], epilog=OVERVIEW,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"lumy-link {__version__}")
    p.add_argument("-C", dest="gdir", metavar="DIR", help="work as if started in DIR (like git -C)")
    register(p.add_subparsers(dest="cmd", required=True))
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        d = getattr(args, "where", None) or getattr(args, "cdir", None) or args.gdir
        args.explicit_dir = bool(d)
        m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9_-]*)?:(.*)", d or "")
        if m and not Path(d).expanduser().exists():
            if args.fn.__name__.removeprefix("cmd_") not in REMOTE_TARGET_CMDS:
                raise project.ProjectError(f"REMOTE:PATH works with {', '.join(REMOTE_TARGET_CMDS)}")
            name = m.group(1)
            if name and getattr(args, "remote", None) not in (None, name):
                raise project.ProjectError(f"{d}: and -r {args.remote}: pick one machine")
            args.remote = getattr(args, "remote", None) or name
            args.remote_target = transport.remote_folder(m.group(2) or "~")
            d = None
        if d:
            p = Path(d).expanduser()
            if not p.is_dir():
                raise project.ProjectError(f"{d}: not a folder")
            os.chdir(p)
        return args.fn(args)
    except ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
