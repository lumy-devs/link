"""The local project: where its root is and what its optional `.lumy/dev.yaml` asks for.

    # .lumy/dev.yaml  (all optional; safe to commit)
    remote: gpu            # a remote *name*; how to reach it stays in your remotes.yaml
    spec: uv               # force a kind instead of detecting one
    python: "3.12"
    apt: [git, build-essential]
    ports: [8888, 6006]
    env: {WANDB_MODE: offline}
    gpus: auto             # auto | all | none
    cpus: "8"
    memory: 32g
    sync_exclude: [data/raw, "*.ckpt"]
    folder: app            # start shells and commands here (a devcontainer's workspaceFolder wins)

A repository is untrusted input, so this file may only shape the environment.
It cannot set hosts, SSH options or devcontainer trust; unknown keys are an error.
"""
from __future__ import annotations

import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .engine import project_name

SPEC_MARKERS = (".devcontainer", ".devcontainer.json", "pyproject.toml", "environment.yml",
                "environment.yaml", "requirements.txt", "Dockerfile", ".lumy")
ALLOWED_KEYS = {"remote", "spec", "python", "apt", "ports", "env", "gpus", "cpus", "memory", "sync_exclude",
                "folder", "remote_path"}


class ProjectError(ValueError):
    pass


@dataclass
class Project:
    root: Path
    config: dict = field(default_factory=dict)
    identity: str | None = None      # what the container name hashes; default: this machine + root
    remote_only: bool = False        # lives on the remote; root holds only its environment files

    @property
    def name(self) -> str:
        return project_name(self.root.name, self.identity or f"{socket.gethostname()}:{self.root}")

    def rel(self, cwd: Path) -> str:
        """cwd relative to the root, '' if at or outside it."""
        try:
            r = cwd.resolve().relative_to(self.root)
        except ValueError:
            return ""
        return "" if str(r) == "." else r.as_posix()


def find_root(start: Path) -> Path:
    start = start.resolve()
    try:
        top = subprocess.run(["git", "-C", str(start), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, check=True).stdout.strip()
        if top:
            return Path(top)
    except (OSError, subprocess.CalledProcessError):
        pass
    for d in (start, *start.parents):
        if any((d / m).exists() for m in SPEC_MARKERS):
            return d
    return start


def load(root: Path | None, cwd: Path | None = None) -> Project:
    root = (root or find_root(cwd or Path.cwd())).resolve()
    if not root.is_dir():
        raise ProjectError(f"{root} is not a directory")
    cfg_path = root / ".lumy" / "dev.yaml"
    cfg = {}
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        if not isinstance(cfg, dict):
            raise ProjectError(f"{cfg_path}: expected a mapping")
        bad = set(cfg) - ALLOWED_KEYS
        if bad:
            raise ProjectError(f"{cfg_path}: key(s) not allowed here: {', '.join(sorted(bad))} "
                               f"(allowed: {', '.join(sorted(ALLOWED_KEYS))})")
        if not isinstance(cfg.get("env", {}), dict):
            raise ProjectError(f"{cfg_path}: env must be a mapping")
        cfg["env"] = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        for key in ("apt", "ports", "sync_exclude"):
            if not isinstance(cfg.get(key, []), list):
                raise ProjectError(f"{cfg_path}: {key} must be a list")
    return Project(root=root, config=cfg)
