"""Named remotes: where code runs. Stored per user, never in a repo.

~/.config/lumy/remotes.yaml (or $LUMY_REMOTES):

    default: gpu
    remotes:
      gpu:
        host: me@gpu.example.org     # or an alias from ~/.ssh/config
        port: 22                     # optional
        identity: ~/.ssh/id_ed25519  # optional
        jump: bastion.example.org    # optional, ssh -J (your own ssh setup for that hop)
        via: bastion                 # optional, another remote here: that hop uses its lumy settings
        runtime: auto                # auto | docker | podman | host
        gpus: auto                   # auto | all | none
        workdir: .lumy               # on the remote, relative to $HOME unless absolute
        ssh_options: [ServerAliveInterval=15]
        images: {python: "python:{python}-slim-bookworm"}   # optional overrides

The name `local` always exists and means this machine, without SSH.

Only this file can say how to connect. A repository's own `.lumy/dev.yaml`
may *name* a remote but never set a host, port, or SSH option, since a cloned
repo is not trusted to choose what runs on this machine.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

RUNTIMES = ("auto", "docker", "podman", "host")
GPUS = ("auto", "all", "none")
# Key exchange: pq = hybrid post-quantum only (ML-KEM / sntrup761 with X25519), so traffic
# recorded today can't be decrypted by a future quantum computer; prefer = those first,
# classic allowed; classic = OpenSSH's defaults.
KEX_MODES = ("pq", "prefer", "classic")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_HOST = re.compile(r"^(?:[A-Za-z0-9._+-]+@)?[A-Za-z0-9._:\[\]-]+$")
_HOSTPORT = re.compile(r"^[A-Za-z0-9._-]+:\d{1,5}$|^\[[0-9A-Fa-f:.]+\]:\d{1,5}$")
_SSH_OPT = re.compile(r"^[A-Za-z]+=[^\s]+$")
# Options that would run a command on this machine.
_LOCAL_EXEC_OPTS = ("proxycommand", "localcommand", "permitlocalcommand", "knownhostscommand")


class RemoteError(ValueError):
    pass


@dataclass
class Remote:
    name: str
    host: str = ""                    # empty only for `local`
    port: int | None = None
    identity: str | None = None
    jump: str | None = None
    runtime: str = "auto"
    gpus: str = "auto"
    workdir: str = ".lumy"
    ssh_options: list[str] = field(default_factory=list)
    images: dict[str, str] = field(default_factory=dict)
    link: dict | None = None          # set by `lumy link`: device id + what it may do
    kex: str = "pq"                   # see KEX_MODES
    via: str | None = None            # another remote to hop through (chains)

    @property
    def is_local(self) -> bool:
        return self.name == "local" and not self.host

    def validate(self) -> Remote:
        if not _NAME.match(self.name):
            raise RemoteError(f"remote name {self.name!r}: use a-z, 0-9, - and _")
        if not self.is_local and not (self.host and _HOST.match(self.host) and not self.host.startswith("-")):
            raise RemoteError(f"{self.name}: host {self.host!r} is not user@host or an ssh alias")
        if self.jump and (not _HOST.match(self.jump.replace(",", "")) or self.jump.startswith("-")):
            raise RemoteError(f"{self.name}: jump {self.jump!r} is not a host")
        if self.port is not None and not (0 < int(self.port) < 65536):
            raise RemoteError(f"{self.name}: bad port {self.port}")
        if self.runtime not in RUNTIMES:
            raise RemoteError(f"{self.name}: runtime must be one of {', '.join(RUNTIMES)}")
        if self.gpus not in GPUS:
            raise RemoteError(f"{self.name}: gpus must be one of {', '.join(GPUS)}")
        if not self.workdir or ".." in Path(self.workdir).parts or "\n" in self.workdir:
            raise RemoteError(f"{self.name}: bad workdir {self.workdir!r}")
        if self.via is not None and (not _NAME.match(self.via) or self.via in (self.name, "local")):
            raise RemoteError(f"{self.name}: via {self.via!r} must name another remote")
        if self.via and self.jump:
            raise RemoteError(f"{self.name}: use either via or jump, not both")
        jt = (self.link or {}).get("jump_to") or []
        if not (isinstance(jt, list) and all(isinstance(x, str) and _HOSTPORT.match(x) for x in jt)):
            raise RemoteError(f"{self.name}: bad jump_to in link record")
        if self.kex not in KEX_MODES:
            raise RemoteError(f"{self.name}: kex must be one of {', '.join(KEX_MODES)}")
        for o in self.ssh_options:
            if o.split("=", 1)[0].lower() == "kexalgorithms":
                raise RemoteError(f"{self.name}: set key exchange with `lumy remote kex {self.name} "
                                  "pq|prefer|classic`, not an ssh option")
            if not _SSH_OPT.match(o):
                raise RemoteError(f"{self.name}: ssh option {o!r} must look like Key=value")
            k, _, v = o.partition("=")
            if k.lower() in _LOCAL_EXEC_OPTS and not (k.lower() == "proxycommand" and v.lower() == "none"):
                raise RemoteError(f"{self.name}: ssh option {o.split('=')[0]} runs local commands; "
                                  "put it in ~/.ssh/config instead if you really want it")
        if self.link is not None and (not isinstance(self.link, dict) or not all(
                isinstance(self.link.get(k), bool) for k in ("compute", "share"))):
            raise RemoteError(f"{self.name}: bad link record")
        return self

    @property
    def may_compute(self) -> bool:
        return self.link is None or self.link["compute"]

    @property
    def may_share(self) -> bool:
        return self.link is None or self.link["share"]

    def to_dict(self) -> dict:
        d = {"host": self.host, "port": self.port, "identity": self.identity, "jump": self.jump,
             "runtime": self.runtime, "gpus": self.gpus, "workdir": self.workdir,
             "ssh_options": self.ssh_options, "images": self.images, "link": self.link, "kex": self.kex,
             "via": self.via}
        defaults = Remote(name=self.name)
        return {k: v for k, v in d.items() if v not in (None, [], {}) and v != getattr(defaults, k)
                or k == "host"}


LOCAL = Remote(name="local", runtime="auto", workdir=".lumy")


def store_path() -> Path:
    if os.environ.get("LUMY_REMOTES"):
        return Path(os.environ["LUMY_REMOTES"])
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "lumy" / "remotes.yaml"


@dataclass
class Store:
    path: Path
    remotes: dict[str, Remote]
    default: str | None = None

    @classmethod
    def load(cls, path: Path | None = None) -> Store:
        path = path or store_path()
        data = yaml.safe_load(path.read_text()) if path.is_file() else {}
        data = data or {}
        remotes = {}
        for name, d in (data.get("remotes") or {}).items():
            if not isinstance(d, dict):
                raise RemoteError(f"{path}: remote {name} must be a mapping")
            unknown = set(d) - (set(Remote.__dataclass_fields__) - {"name"})
            if unknown:
                raise RemoteError(f"{path}: remote {name}: unknown key(s) {', '.join(sorted(unknown))}")
            remotes[name] = Remote(name=name, **d).validate()
        return cls(path=path, remotes=remotes, default=data.get("default"))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"default": self.default,
                "remotes": {n: r.to_dict() for n, r in sorted(self.remotes.items())}}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump({k: v for k, v in data.items() if v}, sort_keys=False))
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)

    def get(self, name: str | None, project_default: str | None = None) -> Remote:
        """-r NAME, then $LUMY_REMOTE, then the repo's `remote:`, then the stored default."""
        name = name or os.environ.get("LUMY_REMOTE") or project_default or self.default
        if not name:
            if len(self.remotes) == 1:
                return next(iter(self.remotes.values()))
            raise RemoteError("no remote chosen: pass --remote NAME, set LUMY_REMOTE, "
                              "or `lumy remote default NAME` (`lumy remote ls` lists them)")
        if name in self.remotes:
            return self.remotes[name]
        if name == "local":
            return LOCAL
        raise RemoteError(f"no remote named {name!r} (`lumy remote add {name} USER@HOST`)")
