"""Which top-level folders of a project are synced to the remote.

Everything is synced unless you untick it (`lumy folders`, or `--pick` on
up/run): the choice is stored as the folders to *skip*, so a folder that
appears later is synced without asking. Top-level files are always synced.

The choice is per device and per checkout, kept outside the repo in
~/.config/lumy/projects/<project>.yaml. Folders the environment needs (the
devcontainer folder, the build context, the launch folder) can't be unticked.

A skipped folder is never deleted on the remote, even with --delete: a big
dataset that already lives there stays.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .envspec import EnvSpec
from .remotes import store_path
from .transport import DEFAULT_EXCLUDES, _excluded, _git_files


def _state_file(project: str) -> Path:
    return store_path().parent / "projects" / f"{project}.yaml"


def load_skip(project: str) -> set[str]:
    f = _state_file(project)
    if not f.is_file():
        return set()
    data = yaml.safe_load(f.read_text()) or {}
    return {str(s) for s in data.get("skip") or [] if "/" not in str(s) and str(s) not in (".", "..")}


def save_skip(project: str, skip: set[str]) -> Path:
    f = _state_file(project)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(yaml.safe_dump({"skip": sorted(skip)}))
    return f


def top_level(root: Path) -> list[str]:
    """Top-level folders that a sync would copy (git view when in a repo)."""
    files = _git_files(root)
    if files is not None:
        dirs = {Path(f).parts[0] for f in files if len(Path(f).parts) > 1}
    else:
        dirs = {p.name for p in root.iterdir() if p.is_dir() and not p.is_symlink()}
    dirs -= {".git", ".lumy"}
    return sorted(d for d in dirs if not _excluded(d, DEFAULT_EXCLUDES))


def required(spec: EnvSpec, launch_rel: str = "") -> set[str]:
    """Top-level folders the environment can't do without."""
    need = set()
    for f in spec.files:
        parts = Path(f).parts
        if len(parts) > 1:
            need.add(parts[0])
    if spec.kind == "devcontainer" and spec.devcontainer_path:
        base = Path(spec.devcontainer_path).parent
        build = (spec.devcontainer or {}).get("build") or {}
        ctx = os.path.normpath(base / (build.get("context") or "."))
        if ctx not in (".", "") and not ctx.startswith(".."):
            need.add(Path(ctx).parts[0])
        if base.parts:
            need.add(base.parts[0])
    if launch_rel:
        need.add(Path(launch_rel).parts[0])
    return need


def effective_skip(project: str, spec: EnvSpec, launch_rel: str = "") -> set[str]:
    return load_skip(project) - required(spec, launch_rel)
