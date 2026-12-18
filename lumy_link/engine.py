"""Remote shell scripts: probe a host, ensure an environment, run in it.

Everything here *returns a script*; the transport runs it. Every value that
comes from the project, the remote config or the command line goes through
shlex.quote (Q) before it is put into a script. Literal values from this module
(paths like /workspace, the digest) are hex/fixed strings.

Container mode, per project:

    image      lumy-dev/<project>:<env digest>   rebuilt only when the spec changes;
                                                 older tags of the project are removed
    container  lumy-<project>                    long-lived (`sleep` as PID 1 under --init),
                                                 recreated when its config hash changes
    workspace  <remote workdir>/work/<project>   bind-mounted at /workspace

Published ports bind to 127.0.0.1 on the remote only; they reach this machine
through the SSH session's -L forwards, never the remote's network.
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shlex
from dataclasses import dataclass, field

from . import envspec
from .envspec import EnvSpec

Q = shlex.quote
_PROJECT = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_ENVKEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
JOB_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$")
# Jobs without an exit file die with their container: record them as killed (137).
ORPHAN_JOBS = ('n=0; for c in "$W"/.lumy/jobs/*.cmd; do [ -f "$c" ] && [ ! -f "${c%.cmd}.exit" ] '
               '&& { echo 137 > "${c%.cmd}.exit"; n=$((n+1)); }; done;')
KEEPALIVE = 'trap "exit 0" TERM INT; while sleep 3600 & wait $!; do :; done'

PROBE = r"""
kv() { printf '%s=%s\n' "$1" "$2"; }
kv uid "$(id -u)"
kv os "$(uname -s)"
kv arch "$(uname -m)"
kv cpus "$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo ?)"
kv mem_mb "$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo ?)"
kv disk_free "$(df -h "$HOME" 2>/dev/null | awk 'NR==2 {print $4}')"
for t in docker podman uv micromamba mamba conda rsync git devcontainer nvidia-smi python3; do
  if command -v "$t" >/dev/null 2>&1; then kv "$t" yes; else kv "$t" no; fi
done
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then kv docker_access ok; else kv docker_access denied; fi
fi
if command -v podman >/dev/null 2>&1; then
  if podman info >/dev/null 2>&1; then kv podman_access ok; else kv podman_access denied; fi
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  kv gpus "$(nvidia-smi -L 2>/dev/null | sed 's/ (UUID.*//' | paste -sd ';' -)"
fi
"""


class EngineError(RuntimeError):
    pass


# Rootless podman keeps images under ~/.local/share/containers. On a network home (university
# pools, clusters) that is slow, quota-limited and makes overlay builds fail, so lumy's own runs
# use a local folder that only this user owns; your own podman setup is left alone.
_STORAGE = r"""lumy_storage() {
  [ -z "${CONTAINERS_STORAGE_CONF:-}" ] || return 0
  "$1" --version 2>/dev/null | grep -qi podman || return 0
  g=$("$1" info --format '{{.Store.GraphRoot}}' 2>/dev/null) || return 0
  [ -n "$g" ] || return 0
  while [ ! -e "$g" ] && [ "$g" != / ]; do g=$(dirname "$g"); done
  case "$(stat -f -c %T "$g" 2>/dev/null)" in nfs*|cifs|smb*|autofs|fuse*|afs|lustre|gpfs|ceph) ;; *) return 0 ;; esac
  for base in ${LUMY_STORAGE_BASES:-/var/tmp /tmp}; do
    case "$(stat -f -c %T "$base" 2>/dev/null)" in ""|nfs*|cifs|smb*|autofs|fuse*|afs|lustre|gpfs|ceph|tmpfs|ramfs) continue ;; esac
    [ "$(df -Pk "$base" 2>/dev/null | awk 'NR==2 {print $4}')" -ge 2000000 ] 2>/dev/null || continue
    L="$base/lumy-$(id -u)"
    mkdir -m 700 "$L" 2>/dev/null || true
    [ -d "$L" ] && [ ! -L "$L" ] && [ -O "$L" ] || continue
    chmod 700 "$L"; mkdir -p "$L/storage" "$L/run"
    [ -f "$L/storage.conf" ] || printf 'lumy: your home is a network drive; container images go to %s instead\n' "$L" >&2
    printf '[storage]\ndriver = "overlay"\ngraphroot = "%s/storage"\nrunroot = "%s/run"\n' "$L" "$L" > "$L/storage.conf"
    export CONTAINERS_STORAGE_CONF="$L/storage.conf"
    return 0
  done
}"""


def storage_prelude(runtime: str) -> str:
    """Shell lines that move podman's storage off a network home for this script."""
    if runtime not in ("docker", "podman"):
        return ""
    return _STORAGE + f"\nlumy_storage {runtime}\n"


def parse_probe(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        k, sep, v = line.partition("=")
        if sep:
            out[k.strip()] = v.strip()
    return out


def resolve_runtime(requested: str, probe: dict[str, str]) -> str:
    if requested != "auto":
        if requested in ("docker", "podman") and probe.get(f"{requested}_access") != "ok":
            raise EngineError(f"runtime {requested} is not usable on the remote "
                              f"({probe.get(requested + '_access', 'not installed')})")
        return requested
    for rt in ("docker", "podman"):
        if probe.get(f"{rt}_access") == "ok":
            return rt
    return "host"


@dataclass
class Options:
    """How the project's container/environment is run (from flags + .lumy/dev.yaml)."""
    ports: list[int] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    gpus: str = "auto"
    cpus: str | None = None
    memory: str | None = None
    trust: bool = False

    def validate(self) -> Options:
        for p in self.ports:
            if not (0 < int(p) < 65536):
                raise EngineError(f"bad port {p}")
        for k in self.env:
            if not _ENVKEY.match(k):
                raise EngineError(f"bad environment variable name {k!r}")
        if self.cpus and not re.fullmatch(r"\d+(\.\d+)?", str(self.cpus)):
            raise EngineError(f"bad cpus {self.cpus!r}")
        if self.memory and not re.fullmatch(r"\d+[kmgKMG]?", str(self.memory)):
            raise EngineError(f"bad memory {self.memory!r} (e.g. 8g)")
        return self


def project_name(slug: str, identity: str) -> str:
    """Directory name + hash of where it lives, so two clones never share a container."""
    s = re.sub(r"[^a-z0-9-]+", "-", slug.lower()).strip("-")[:40] or "project"
    h = hashlib.sha256(identity.encode()).hexdigest()[:8]
    name = f"{s}-{h}"
    assert _PROJECT.match(name)
    return name


_DCVAR = re.compile(r"\$\{([^}]+)\}")


def expand_dc_vars(value: str, project_dir_name: str) -> str | None:
    """devcontainer.json ${...} variables that mean something on a remote; None if others."""
    def sub(m):
        v = m.group(1)
        if v in ("localWorkspaceFolderBasename", "containerWorkspaceFolderBasename"):
            return project_dir_name
        if v.startswith("localEnv:"):
            name, _, default = v[len("localEnv:"):].partition(":")
            return os.environ.get(name, default)
        raise KeyError(v)
    try:
        return _DCVAR.sub(sub, value)
    except KeyError:
        return None


def _abs_path(p: str | None) -> str | None:
    if not p or not p.startswith("/"):
        return None
    p = posixpath.normpath(p)
    return None if p == "/" or "\n" in p else p


def _under(p: str, base: str) -> bool:
    return p == base or p.startswith(base.rstrip("/") + "/")


def clean_rel(folder: str | None) -> str:
    """A folder inside the project, as a normalised relative path ('' = the root)."""
    if not folder:
        return ""
    rel = posixpath.normpath(str(folder))
    if rel.startswith(("/", "..")) or "\n" in rel:
        raise EngineError(f"folder {folder!r} must be inside the project")
    return "" if rel == "." else rel


def mount_target(spec: EnvSpec, project_dir_name: str) -> str | None:
    wm = (spec.devcontainer or {}).get("workspaceMount")
    if not isinstance(wm, str):
        return None
    for part in wm.split(","):          # source= may use local-only variables; only target matters
        k, _, v = part.partition("=")
        if k.strip() in ("target", "dst", "destination"):
            return _abs_path(expand_dc_vars(v.strip(), project_dir_name))
    return None


def layout(spec: EnvSpec, project_dir_name: str, folder: str | None = None) -> tuple[str, str]:
    """(where the project is mounted in the container, folder to start in relative to it).

    devcontainer: mounted at workspaceMount's target, else /workspaces/<dir>, else at
    workspaceFolder when that lies outside it; starts in workspaceFolder. Other kinds:
    mounted at /workspace; starts in `folder:` from .lumy/dev.yaml.
    """
    if spec.kind != "devcontainer":
        return envspec.WORKSPACE, clean_rel(folder)
    default = f"/workspaces/{project_dir_name}"
    dc = spec.devcontainer or {}
    wf = _abs_path(expand_dc_vars(dc["workspaceFolder"], project_dir_name)) if dc.get("workspaceFolder") else None
    mount = mount_target(spec, project_dir_name) or (default if not wf or _under(wf, default) else wf)
    if wf and _under(wf, mount):
        return mount, "" if wf == mount else posixpath.relpath(wf, mount)
    return mount, clean_rel(folder)


def start_dir(launch_rel: str, cwd_rel: str) -> str:
    """Start in the launch folder, unless you're already somewhere inside it."""
    if not launch_rel or cwd_rel == launch_rel or cwd_rel.startswith(launch_rel + "/"):
        return cwd_rel
    return launch_rel


def container_workspace(spec: EnvSpec, project_dir_name: str) -> str:
    return layout(spec, project_dir_name)[0]


def image_id(spec: EnvSpec, images: dict | None = None) -> str:
    """The spec digest plus the recipe lumy generates for it, so a changed recipe
    (new lumy version, different base image override) also means a new image."""
    recipe = envspec.render_dockerfile(spec, images) or ""
    return hashlib.sha256(f"{spec.digest}\0{recipe}".encode()).hexdigest()[:16]


def config_hash(spec: EnvSpec, opts: Options, runtime: str, ws: str, images: dict | None = None) -> str:
    # Ports are not part of it: they only ever grow (see _container_script).
    body = {"image": image_id(spec, images), "gpus": opts.gpus,
            "cpus": opts.cpus, "memory": opts.memory, "runtime": runtime, "ws": ws, "v": 1}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def _dc_user(spec: EnvSpec) -> str | None:
    dc = spec.devcontainer or {}
    return dc.get("remoteUser") or dc.get("containerUser")


def _shell_cmd() -> list[str]:
    # Not a login shell: Debian's /etc/profile resets PATH and would hide the env.
    return ["sh", "-c", 'if command -v bash >/dev/null 2>&1; then exec bash; else exec sh; fi']


@dataclass
class Request:
    """One `up` / `run` / `shell`: everything a script needs."""
    project: str
    project_dir_name: str
    workspace: str          # shell expression for the workspace on the remote host
    spec: EnvSpec
    opts: Options
    runtime: str            # docker | podman | host
    images: dict[str, str] = field(default_factory=dict)
    command: list[str] | None = None   # None: interactive shell
    cwd_rel: str = ""                  # where to start, relative to the mount
    launch_rel: str = ""               # the configured launch folder (lifecycle hooks run there)
    tty: bool = False
    detach_id: str | None = None
    use_devcontainer_cli: bool = False
    fixed_ports: bool = False          # publish container port P on remote P (the `local` remote)

    @property
    def name(self) -> str:
        return f"lumy-{self.project}"

    @property
    def tag(self) -> str:
        return f"lumy-dev/{self.project}:{image_id(self.spec, self.images)}"


def two_phase(req: Request) -> bool:
    """Containers run in two steps: ensure (reports the port map), then exec with
    SSH forwards pointed at it. Host and devcontainer-CLI modes are one script."""
    return req.runtime != "host" and not (req.spec.kind == "devcontainer" and req.use_devcontainer_cli)


def ensure_and_exec(req: Request) -> str:
    """One-shot script for host / devcontainer-CLI mode."""
    req.opts.validate()
    if req.runtime == "host":
        return _host_script(req)
    if req.spec.kind == "devcontainer" and req.use_devcontainer_cli:
        return _devcontainer_cli_script(req)
    raise EngineError("container mode runs in two phases: ensure_script() then exec_script()")


def ensure_script(req: Request) -> str:
    req.opts.validate()
    return _container_script(req)


def exec_script(req: Request) -> str:
    ws = container_workspace(req.spec, req.project_dir_name)
    return "\n".join(["set -e", 'log() { printf "lumy: %s\\n" "$*" >&2; }', f"RT={req.runtime}",
                      storage_prelude(req.runtime), f"W={req.workspace}", _container_exec(req, ws)]) + "\n"


_PORT_LINE = re.compile(r"^LUMY_PORT (\d+)/tcp -> (?:127\.0\.0\.1|0\.0\.0\.0|\[::1?\]):(\d+)$")


def parse_ports(stdout: str) -> dict[int, int]:
    """container port -> remote loopback port, from ensure_script's output."""
    out = {}
    for line in stdout.splitlines():
        m = _PORT_LINE.match(line.strip())
        if m:
            out[int(m.group(1))] = int(m.group(2))
    return out


# ------------------------------------------------------------ container mode

def _build_block(req: Request) -> str:
    spec, rt = req.spec, "$RT"
    tag = Q(req.tag)
    label = f"--label lumy.dev.project={Q(req.project)}"
    uid_args = '--build-arg LUMY_UID="$(id -u)" --build-arg LUMY_GID="$(id -g)"'
    lines = [f'if ! {rt} image inspect {tag} >/dev/null 2>&1; then',
             f'  log "building {req.tag} ({spec.kind})"']
    df = envspec.render_dockerfile(spec, req.images)
    if df is not None:
        ctx = f'"$W"/.lumy/build/{spec.digest}'
        lines += [f'  rm -rf {ctx} && mkdir -p {ctx}']
        for f in spec.files:
            lines.append(f'  cp "$W"/{Q(f)} {ctx}/')
        lines += [f"  cat > {ctx}/Dockerfile <<'LUMY_DOCKERFILE_EOF'", df.rstrip("\n"),
                  "LUMY_DOCKERFILE_EOF",
                  f'  {rt} build {uid_args} {label} -t {tag} {ctx} >&2',
                  f'  rm -rf {ctx}']
    elif spec.kind == "dockerfile":
        lines.append(f'  {rt} build {label} -t {tag} -f "$W"/Dockerfile "$W" >&2')
    else:  # devcontainer, built-in runner
        dc = spec.devcontainer or {}
        build = dc.get("build") or {}
        dfile = build.get("dockerfile") or dc.get("dockerFile")
        base = spec.devcontainer_path.rsplit("/", 1)[0] if "/" in spec.devcontainer_path else "."
        if dfile:
            context = build.get("context") or "."
            args = " ".join(f"--build-arg {Q(f'{k}={v}')}" for k, v in (build.get("args") or {}).items())
            target = f"--target {Q(build['target'])}" if build.get("target") else ""
            lines.append(f'  {rt} build {label} {args} {target} -t {tag} '
                         f'-f "$W"/{Q(base + "/" + dfile)} "$W"/{Q(base + "/" + context)} >&2')
        elif dc.get("image"):
            lines += [f'  {rt} pull {Q(dc["image"])} >&2', f'  {rt} tag {Q(dc["image"])} {tag}']
        else:
            raise EngineError("devcontainer.json has neither 'image' nor 'build.dockerfile'")
    lines.append("fi")
    return "\n".join(lines)


def _run_args(req: Request, ws: str, cfg: str) -> str:
    a = [f"--name {Q(req.name)}", f"--label lumy.dev.cfg={cfg}", f"--label lumy.dev.project={Q(req.project)}",
         "--init", f'-v "$W":{Q(ws)}:z', f"-w {Q(ws)}", "--entrypoint /bin/sh", '$USERNS', "$GPU"]
    a += ['--label "lumy.dev.ports=$PORTS"', "$PUB"]
    if req.opts.cpus:
        a.append(f"--cpus {Q(str(req.opts.cpus))}")
    if req.opts.memory:
        a.append(f"--memory {Q(str(req.opts.memory))}")
    dc = req.spec.devcontainer or {}
    for k, v in (dc.get("containerEnv") or {}).items():
        a.append(f"-e {Q(f'{k}={v}')}")
    if dc.get("containerUser"):
        a.append(f"-u {Q(dc['containerUser'])}")
    if req.opts.trust:  # check_devcontainer() refused these without --trust
        a += [Q(str(x)) for x in dc.get("runArgs") or []]
        if dc.get("privileged"):
            a.append("--privileged")
        a += [f"--cap-add {Q(c)}" for c in dc.get("capAdd") or []]
        a += [f"--security-opt {Q(s)}" for s in dc.get("securityOpt") or []]
        for m in dc.get("mounts") or []:
            a.append(f"--mount {Q(m if isinstance(m, str) else ','.join(f'{k}={v}' for k, v in m.items()))}")
    return " ".join(a)


def _exec_argv(req: Request, ws: str, command: list[str]) -> str:
    """`$RT exec ...` options + command, already quoted."""
    flags = ["-i"] + (["-t"] if req.tty and not req.detach_id else [])
    env = dict((req.spec.devcontainer or {}).get("remoteEnv") or {})
    env.update(req.opts.env)
    env["LUMY_PROJECT"] = req.project
    env["LUMY_WORKSPACE"] = ws
    flags += [f"-e {Q(f'{k}={v}')}" for k, v in env.items() if v is not None]
    if _dc_user(req.spec):
        flags.append(f"-u {Q(_dc_user(req.spec))}")
    wd = ws + ("/" + req.cwd_rel if req.cwd_rel else "")
    flags.append(f"-w {Q(wd)}")
    return " ".join(flags) + " " + Q(req.name) + " " + shlex.join(envspec.exec_prefix(req.spec) + command)


def _hook(req: Request, ws: str, cmds: list[str], what: str) -> str:
    out = []
    ws = ws + ("/" + req.launch_rel if req.launch_rel else "")
    user = f"-u {Q(_dc_user(req.spec))} " if _dc_user(req.spec) else ""
    for c in cmds:
        out.append(f'  log "{what}: "{Q(c)}')
        out.append(f"  $RT exec {user}-w {Q(ws)} {Q(req.name)} "
                   f"{shlex.join(envspec.exec_prefix(req.spec) + ['sh', '-c', c])} >&2")
    return "\n".join(out) or "  :"


def _container_script(req: Request) -> str:
    ws = container_workspace(req.spec, req.project_dir_name)
    cfg = config_hash(req.spec, req.opts, req.runtime, ws, req.images)
    gpus = req.opts.gpus
    s = [
        "set -e",
        'log() { printf "lumy: %s\\n" "$*" >&2; }',
        f"RT={req.runtime}",
        storage_prelude(req.runtime),
        f"W={req.workspace}",
        'mkdir -p "$W"/.lumy/jobs',
        f"GPUS={Q(gpus)}",
        ('GPU=; if [ "$GPUS" = all ] || { [ "$GPUS" = auto ] && command -v nvidia-smi >/dev/null 2>&1 '
        '&& nvidia-smi -L >/dev/null 2>&1; }; then '
        'if [ "$RT" = podman ]; then GPU="--device nvidia.com/gpu=all"; else GPU="--gpus all"; fi; fi'),
        'USERNS=; if [ "$RT" = podman ] && [ "$(id -u)" != 0 ]; then USERNS="--userns=keep-id"; fi',
        _build_block(req),
        f'cur=$($RT inspect -f \'{{{{index .Config.Labels "lumy.dev.cfg"}}}}\' {Q(req.name)} 2>/dev/null || true)',
        f'curports=$($RT inspect -f \'{{{{index .Config.Labels "lumy.dev.ports"}}}}\' {Q(req.name)} 2>/dev/null || true)',
        'case "$curports" in *"no value"*) curports= ;; esac',
        f'WANT={Q(" ".join(str(p) for p in sorted({int(p) for p in req.opts.ports})))}',
        # Published ports accumulate: asking for one that is already there never
        # recreates the container (and kills its jobs); a new one does, keeping the old.
        'newport=; for p in $WANT; do case " $curports " in *" $p "*) ;; *) newport=1 ;; esac; done',
        'PORTS=$(for p in $WANT $curports; do echo "$p"; done | sort -un | tr "\\n" " ")',
        # Random loopback ports on the remote: no clash with its other services or
        # projects; the SSH forward maps them back to the same number locally.
        f"FIXED={'1' if req.fixed_ports else ''}",
        "LO=127.0.0.1",
        ('PUB=; for p in $PORTS; do if [ -n "$FIXED" ]; then PUB="$PUB -p $LO:$p:$p"; '
        'else PUB="$PUB -p $LO::$p"; fi; done'),
        (f'why=; if [ -n "$cur" ] && [ "$cur" != {cfg} ]; then why="environment changed"; '
        'elif [ -n "$cur" ] && [ -n "$newport" ]; then why="publishing port(s) $WANT"; fi'),
        ('if [ -n "$why" ]; then '
         f'{ORPHAN_JOBS} [ "$n" = 0 ] || log "warning: stopped $n running job(s)"; '
         f'log "$why: recreating {req.name}"; $RT rm -f {Q(req.name)} >/dev/null; cur=; fi'),
        'fresh=; started=',
        'if [ -z "$cur" ]; then',
        f'  log "starting {req.name}"',
        # A container that failed to start is removed, so the next run recreates it
        # instead of retrying the same broken config.
        (f"  $RT run -d {_run_args(req, ws, cfg)} {Q(req.tag)} -c {Q(KEEPALIVE)} >/dev/null "
         f"|| {{ $RT rm -f {Q(req.name)} >/dev/null 2>&1; log 'could not start the container'; exit 1; }}"),
        "  fresh=1",
        f"elif [ \"$($RT inspect -f '{{{{.State.Running}}}}' {Q(req.name)})\" != true ]; then",
        (f"  $RT start {Q(req.name)} >/dev/null || {{ $RT rm -f {Q(req.name)} >/dev/null 2>&1; "
         "log 'could not restart the container; removed it, run again to recreate'; exit 1; }"),
        "  started=1",
        "fi",
        'if [ -n "$fresh" ]; then',
        _hook(req, ws, envspec.post_create(req.spec), "post-create"),
        "fi",
        'if [ -n "$fresh$started" ]; then',
        _hook(req, ws, envspec.post_start(req.spec), "post-start"),
        # Drop older images of this project now that nothing uses them.
        # By name, not label: a devcontainer `image` is only re-tagged and carries no
        # label of ours; removing the tag leaves that base image alone. (podman shows
        # the name as localhost/lumy-dev/..., hence the suffix match.)
        (f"  $RT images --filter reference={Q('lumy-dev/' + req.project)} --format "
         "'{{.Repository}}:{{.Tag}}' 2>/dev/null | while read -r t; do "
         f'case "$t" in {Q(req.tag)}|*/{Q(req.tag)}) ;; *) $RT rmi "$t" >/dev/null 2>&1 || true ;; esac; done'),
        "fi",
        f"$RT port {Q(req.name)} 2>/dev/null | sed 's/^/LUMY_PORT /' || true",
    ]
    return "\n".join(s) + "\n"


def _container_exec(req: Request, ws: str) -> str:
    if req.detach_id:
        jid = req.detach_id
        assert JOB_ID.match(jid)
        inner = (f"{shlex.join(req.command or [])} > {Q(ws)}/.lumy/jobs/{jid}.log 2>&1; "
                 f"echo $? > {Q(ws)}/.lumy/jobs/{jid}.exit")
        cmd = ["sh", "-c", inner]
        return (f'printf "%s\\n" {Q(shlex.join(req.command or []))} > "$W"/.lumy/jobs/{jid}.cmd\n'
                f"$RT exec -d {_exec_argv(req, ws, cmd).replace('-i ', '', 1)}\n"
                f'log "started job {jid}"')
    if req.command is None:
        return f"exec $RT exec {_exec_argv(req, ws, _shell_cmd())}"
    return f"exec $RT exec {_exec_argv(req, ws, req.command)}"


# ------------------------------------------------------- devcontainer CLI mode

def _devcontainer_cli_script(req: Request) -> str:
    idl = f"--id-label lumy.dev.project={Q(req.project)}"
    up = f'devcontainer up --workspace-folder "$W" {idl} >&2'
    cmd = req.command if req.command is not None else _shell_cmd()
    ex = f'devcontainer exec --workspace-folder "$W" {idl} {shlex.join(cmd)}'
    s = ["set -e", storage_prelude("docker"), f"W={req.workspace}", 'mkdir -p "$W"/.lumy/jobs', up]
    if req.detach_id:
        jid = req.detach_id
        s.append(f'nohup {ex} > "$W"/.lumy/jobs/{jid}.log 2>&1 < /dev/null &')
        s.append(f'printf "%s\\n" {Q(shlex.join(cmd))} > "$W"/.lumy/jobs/{jid}.cmd')
    else:
        s.append("exec " + ex)
    return "\n".join(s) + "\n"


# ------------------------------------------------------------------ host mode

def _host_script(req: Request) -> str:
    spec = req.spec
    if spec.kind in ("devcontainer", "dockerfile"):
        raise EngineError(f"a {spec.kind} project needs docker or podman on the remote "
                          "(remote runtime is 'host'); use --spec to pick uv/conda/pip instead")
    d = spec.digest
    s = ["set -e", 'log() { printf "lumy: %s\\n" "$*" >&2; }', f"W={req.workspace}",
         'LUMY_WORKSPACE="$W"; export LUMY_WORKSPACE',
         'mkdir -p "$W"/.lumy/jobs', 'cd "$W"', 'have=$(cat .lumy/env.digest 2>/dev/null || true)']
    if spec.kind == "uv":
        sync = "uv sync" + (" --frozen" if spec.frozen else "")
        s += [('command -v uv >/dev/null 2>&1 || { log "uv is not installed on the remote '
              '(curl -LsSf https://astral.sh/uv/install.sh | sh)"; exit 127; }'),
              f'if [ "$have" != {d} ] || [ ! -d .venv ]; then log "{sync}"; {sync} >&2; echo {d} > .lumy/env.digest; fi',
              ". .venv/bin/activate"]
        prefix: list[str] = []
    elif spec.kind == "conda":
        env_file = Q(spec.files[0])
        s += ['CONDA=; for c in micromamba mamba conda; do command -v $c >/dev/null 2>&1 && { CONDA=$c; break; }; done',
              '[ -n "$CONDA" ] || { log "no micromamba/mamba/conda on the remote"; exit 127; }',
              (f'if [ "$have" != {d} ] || [ ! -d .lumy/env ]; then log "creating conda env with $CONDA"; '
              'rm -rf .lumy/env; '
              f'if [ "$CONDA" = micromamba ]; then micromamba create -y -p "$W"/.lumy/env -f {env_file} >&2; '
              f'else "$CONDA" env create -p "$W"/.lumy/env -f {env_file} >&2; fi; echo {d} > .lumy/env.digest; fi'),
              # A wrapper, so detached jobs and `exec` work alike (a shell function would not).
              'NOCAP=; [ "$CONDA" = micromamba ] || NOCAP=--no-capture-output',
              ('printf \'#!/bin/sh\\nexec %s run %s -p "%s" "$@"\\n\' "$(command -v "$CONDA")" "$NOCAP" '
              '"$W/.lumy/env" > .lumy/run && chmod +x .lumy/run')]
        prefix = ["$W/.lumy/run"]
    elif spec.kind == "pip":
        s += ['if [ "$have" != ' + d + ' ] || [ ! -d .lumy/venv ]; then log "creating venv"; '
              'rm -rf .lumy/venv; python3 -m venv .lumy/venv && .lumy/venv/bin/pip install -q -r requirements.txt >&2; '
              f'echo {d} > .lumy/env.digest; fi', ". .lumy/venv/bin/activate"]
        prefix = []
    else:
        prefix = []
    for k, v in {**req.opts.env, "LUMY_PROJECT": req.project}.items():
        s.append(f"export {k}={Q(v)}")
    if req.cwd_rel:
        s.append(f"cd {Q(req.cwd_rel)}")

    def render(cmd: list[str]) -> str:
        # $W stays expandable; everything else is quoted.
        pre = " ".join(p if p.startswith("$") else Q(p) for p in prefix)
        pre = pre.replace("$W/.lumy/run", '"$W"/.lumy/run')
        return (pre + " " if pre else "") + shlex.join(cmd)

    cmd = req.command if req.command is not None else ["sh", "-c", 'exec "${SHELL:-sh}" -i']
    if req.detach_id:
        jid = req.detach_id
        s += [f'printf "%s\\n" {Q(shlex.join(cmd))} > "$W"/.lumy/jobs/{jid}.cmd',
              (f'nohup sh -c {Q(render(cmd) + " ; echo $? > ")}"$W"/.lumy/jobs/{jid}.exit '
              f'> "$W"/.lumy/jobs/{jid}.log 2>&1 < /dev/null &'),
              f'log "started job {jid}"']
    else:
        s.append("exec " + render(cmd))
    return "\n".join(s) + "\n"


# ------------------------------------------------------------- other scripts

def ports_script(runtime: str, project: str) -> str:
    return storage_prelude(runtime) + f"{runtime} port {Q('lumy-' + project)} 2>/dev/null | sed 's/^/LUMY_PORT /' || true\n"


def status_script(runtime: str, project: str | None) -> str:
    flt = f"label=lumy.dev.project={Q(project)}" if project else "label=lumy.dev.project"
    if runtime == "host":
        return "echo 'runtime: host (no containers)'\n"
    return storage_prelude(runtime) + (f"{runtime} ps -a --filter {flt} --format "
            "'{{.Names}}\t{{.Status}}\t{{.Image}}'\n")


def down_script(runtime: str, project: str, workspace: str, *, remove: bool, purge: bool) -> str:
    name = Q(f"lumy-{project}")
    s = ["set -e", storage_prelude(runtime), f"W={workspace}"]
    if runtime != "host":
        if remove or purge:
            s.append(f"{runtime} rm -f {name} >/dev/null 2>&1 || true")
            # Untag by name: our builds go away, a re-tagged devcontainer base image stays.
            s.append(f"{runtime} images --filter reference={Q('lumy-dev/' + project)} "
                     "--format '{{.Repository}}:{{.Tag}}' | sort -u | "
                     f"xargs -r {runtime} rmi >/dev/null 2>&1 || true")
        else:
            s.append(f"{runtime} stop -t 5 {name} >/dev/null 2>&1 || true")
        s.append(ORPHAN_JOBS + ' [ "$n" = 0 ] || echo "stopped $n running job(s)" >&2')
    if purge:
        s.append('case "$W" in */work/*) rm -rf "$W" ;; *) echo "not purging $W" >&2 ;; esac')
    return "\n".join(s) + "\n"


def jobs_script(workspace: str) -> str:
    return (f"W={workspace}; cd \"$W\"/.lumy/jobs 2>/dev/null || exit 0\n"
            "for c in $(ls -1 *.cmd 2>/dev/null | sort); do id=${c%.cmd}; "
            "if [ -f \"$id.exit\" ]; then st=\"exit $(cat \"$id.exit\")\"; else st=running; fi; "
            "printf '%s\\t%s\\t%s\\n' \"$id\" \"$st\" \"$(cat \"$c\")\"; done\n")


def logs_script(workspace: str, job_id: str, follow: bool) -> str:
    if not JOB_ID.match(job_id):
        raise EngineError(f"not a job id: {job_id!r}")
    j = f'"$W"/.lumy/jobs/{job_id}'
    s = f"W={workspace}\n[ -f {j}.log ] || {{ echo 'no such job' >&2; exit 2; }}\n"
    if not follow:
        return s + f"cat {j}.log\n[ -f {j}.exit ] && exit $(cat {j}.exit) || exit 0\n"
    return s + (f"tail -n +1 -f {j}.log & t=$!\n"
                f"while [ ! -f {j}.exit ]; do sleep 1; done; sleep 1; kill $t 2>/dev/null\n"
                f"exit $(cat {j}.exit)\n")
