"""Find out what environment a project wants, and turn it into a container recipe.

Detection order (first match wins, `--spec` overrides):

    devcontainer   .devcontainer/devcontainer.json or .devcontainer.json
    uv             pyproject.toml (uv.lock used when present: `uv sync --frozen`)
    conda          environment.yml / environment.yaml
    pip            requirements.txt
    dockerfile     Dockerfile
    none           nothing found: a plain Python image

`EnvSpec.digest` covers every file the environment is built from plus the
options that shape it, so the remote side rebuilds exactly when one changes and
reuses the image otherwise.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

KINDS = ("devcontainer", "uv", "conda", "pip", "dockerfile", "none")

# Helper images (only a binary is copied out of them) are pinned by digest.
# Base images stay on a tag so they pick up distro security rebuilds; the Python
# one is per project version. A remote may override any (remotes.yaml `images:`).
DEFAULT_IMAGES = {
    "uv": "ghcr.io/astral-sh/uv:0.11.19@sha256:b46b03ddfcfbf8f547af7e9eaefdf8a39c8cebcba7c98858d3162bd28cf536f6",
    "micromamba": "mambaorg/micromamba:2.3.3"
                  "@sha256:800e7ade3ffe29c9a9ac2026163131495f8197c3852e572c5835beb4e8a33cd6",
    "python": "python:{python}-slim-bookworm",
    "debian": "debian:bookworm-slim",
}
DEFAULT_PYTHON = "3.12"

# The workspace is mounted here, and generated images put their environment
# outside it so the bind mount cannot hide it.
WORKSPACE = "/workspace"
VENV = "/opt/venv"
CONDA_PREFIX = "/opt/conda"

# devcontainer.json keys that hand the repo power over the remote host itself
# (not just over the container): refused unless the user says --trust.
UNSAFE_DEVCONTAINER_KEYS = ("runArgs", "mounts", "privileged", "capAdd", "securityOpt", "init",
                            "appPort")
# workspaceMount: only its target (where the project appears in the container) is used.
# Keys whose command would run on the *local* machine: never supported.
LOCAL_COMMAND_KEYS = ("initializeCommand",)


class SpecError(ValueError):
    pass


@dataclass
class EnvSpec:
    kind: str
    root: Path
    files: list[str]                 # spec files, relative to root
    python: str = DEFAULT_PYTHON
    apt: list[str] = field(default_factory=list)
    devcontainer: dict | None = None
    devcontainer_path: str | None = None
    frozen: bool = False             # uv.lock present

    @property
    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"kind": self.kind, "python": self.python, "apt": sorted(self.apt),
                             "v": 1}, sort_keys=True).encode())
        for rel in sorted(self.files):
            p = self.root / rel
            h.update(rel.encode() + b"\0")
            h.update(p.read_bytes() if p.is_file() else b"<missing>")
            h.update(b"\0")
        return h.hexdigest()[:16]


# ---------------------------------------------------------------- detection

def strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments and trailing commas, leaving strings alone."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                raise SpecError("unterminated /* comment in devcontainer.json")
            i = j + 2
        else:
            out.append(c)
            i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def load_devcontainer(path: Path) -> dict:
    try:
        data = json.loads(strip_jsonc(path.read_text()))
    except json.JSONDecodeError as e:
        raise SpecError(f"{path}: not valid JSON(C): {e}") from None
    if not isinstance(data, dict):
        raise SpecError(f"{path}: expected an object")
    return data


def python_version(root: Path) -> str | None:
    """`.python-version`, else the lower bound of requires-python."""
    pv = root / ".python-version"
    if pv.is_file():
        m = re.match(r"\s*(?:cpython-|python)?(\d+\.\d+)", pv.read_text())
        if m:
            return m.group(1)
    pp = root / "pyproject.toml"
    if pp.is_file():
        m = re.search(r'^\s*requires-python\s*=\s*["\']([^"\']+)', pp.read_text(), re.MULTILINE)
        if m:
            low = re.search(r">=?\s*(\d+)\.(\d+)", m.group(1)) or re.search(r"~=\s*(\d+)\.(\d+)", m.group(1))
            if low:
                major, minor = int(low.group(1)), int(low.group(2))
                # Don't pick something too old to have a current slim image.
                return f"{major}.{max(minor, 9)}" if major == 3 else f"{major}.{minor}"
    return None


def detect(root: Path, kind: str | None = None, *, python: str | None = None,
           apt: list[str] | None = None) -> EnvSpec:
    root = root.resolve()
    found: dict[str, list[str]] = {}
    for rel in (".devcontainer/devcontainer.json", ".devcontainer.json"):
        if (root / rel).is_file():
            found["devcontainer"] = [rel]
            break
    if (root / "pyproject.toml").is_file():
        found["uv"] = [f for f in ("pyproject.toml", "uv.lock", ".python-version") if (root / f).is_file()]
    for rel in ("environment.yml", "environment.yaml"):
        if (root / rel).is_file():
            found["conda"] = [rel]
            break
    if (root / "requirements.txt").is_file():
        found["pip"] = ["requirements.txt"] + [f for f in (".python-version",) if (root / f).is_file()]
    if (root / "Dockerfile").is_file():
        found["dockerfile"] = ["Dockerfile"]

    if kind is None:
        kind = next((k for k in KINDS if k in found), "none")
    elif kind not in KINDS:
        raise SpecError(f"unknown spec '{kind}' (one of: {', '.join(KINDS)})")
    elif kind != "none" and kind not in found:
        raise SpecError(f"--spec {kind}: no {kind} files in {root}")

    spec = EnvSpec(kind=kind, root=root, files=found.get(kind, []),
                   python=python or python_version(root) or DEFAULT_PYTHON,
                   apt=list(apt if apt is not None else ["git"]))
    if kind == "uv":
        spec.frozen = (root / "uv.lock").is_file()
    if kind == "devcontainer":
        rel = found["devcontainer"][0]
        dc = load_devcontainer(root / rel)
        spec.devcontainer, spec.devcontainer_path = dc, rel
        build = dc.get("build") or {}
        if dc.get("dockerFile") or build.get("dockerfile"):
            df = (Path(rel).parent / (build.get("dockerfile") or dc.get("dockerFile"))).as_posix()
            spec.files.append(df)
    return spec


def check_devcontainer(spec: EnvSpec, trust: bool) -> list[str]:
    """Return warnings; raise if the file needs trust it was not given."""
    dc = spec.devcontainer or {}
    for k in LOCAL_COMMAND_KEYS:
        if k in dc:
            raise SpecError(f"devcontainer.json '{k}' runs on this machine; lumy never runs it. "
                            "Remove it or use the devcontainer CLI.")
    unsafe = [k for k in UNSAFE_DEVCONTAINER_KEYS if dc.get(k)]
    if unsafe and not trust:
        raise SpecError(f"devcontainer.json sets {', '.join(unsafe)}, which can reach the remote host "
                        "beyond the container. Read it, then rerun with --trust.")
    warnings = []
    if dc.get("dockerComposeFile"):
        raise SpecError("compose-based devcontainers need the devcontainer CLI on the remote "
                        "(npm i -g @devcontainers/cli); lumy uses it automatically when present.")
    wm = dc.get("workspaceMount")
    if isinstance(wm, str) and "source=${localWorkspaceFolder}," not in wm + ",":
        warnings.append("devcontainer workspaceMount: only its target is used; the synced project "
                        "is what gets mounted there")
    if dc.get("features"):
        warnings.append("devcontainer 'features' are ignored by the built-in runner; install the "
                        "devcontainer CLI on the remote to get them.")
    return warnings


# ---------------------------------------------------------------- recipes

_USER_SETUP = """\
ARG LUMY_UID=1000
ARG LUMY_GID=1000
RUN if [ "$LUMY_UID" != 0 ]; then \\
      (getent group "$LUMY_GID" >/dev/null || groupadd -g "$LUMY_GID" dev) && \\
      useradd -m -o -u "$LUMY_UID" -g "$LUMY_GID" -s /bin/bash dev; \\
    fi
"""


def _apt(pkgs: list[str]) -> str:
    if not pkgs:
        return ""
    for p in pkgs:
        if not re.fullmatch(r"[a-z0-9][a-z0-9+.-]*", p):
            raise SpecError(f"not an apt package name: {p!r}")
    return ("RUN apt-get update && apt-get install -y --no-install-recommends "
            f"{' '.join(sorted(set(pkgs)))} && rm -rf /var/lib/apt/lists/*\n")


def _chown_and_user(path: str) -> str:
    return (f'RUN if [ "$LUMY_UID" != 0 ]; then chown -R "$LUMY_UID:$LUMY_GID" {path}; fi\n'
            "USER ${LUMY_UID}:${LUMY_GID}\n")


def render_dockerfile(spec: EnvSpec, images: dict | None = None) -> str | None:
    """Dockerfile for generated kinds; None for devcontainer/dockerfile (theirs is used)."""
    im = {**DEFAULT_IMAGES, **(images or {})}
    py_image = im["python"].format(python=spec.python)
    if spec.kind in ("devcontainer", "dockerfile"):
        return None
    if spec.kind == "uv":
        copies = " ".join(f for f in spec.files)
        sync = "uv sync --no-install-workspace" + (" --frozen" if spec.frozen else "")
        return (f"FROM {im['uv']} AS uv\nFROM {py_image}\n" + _apt(spec.apt) + _USER_SETUP
                + "COPY --from=uv /uv /uvx /usr/local/bin/\n"
                + f"ENV UV_PROJECT_ENVIRONMENT={VENV} VIRTUAL_ENV={VENV} UV_LINK_MODE=copy \\\n"
                + f"    PATH={VENV}/bin:$PATH\n"
                + f"RUN mkdir -p {VENV} /tmp/spec\n" + _chown_and_user(f"{VENV} /tmp/spec")
                + f"WORKDIR /tmp/spec\nCOPY {copies} ./\nRUN {sync}\nWORKDIR {WORKSPACE}\n")
    if spec.kind == "conda":
        env_file = spec.files[0]
        # debian-slim ships without CA certificates; micromamba refuses to download without them.
        return (f"FROM {im['micromamba']} AS mamba\nFROM {im['debian']}\n"
                + _apt([*spec.apt, "ca-certificates"]) + _USER_SETUP
                + "COPY --from=mamba /bin/micromamba /usr/local/bin/micromamba\n"
                + f"ENV MAMBA_ROOT_PREFIX=/opt/mamba CONDA_PREFIX={CONDA_PREFIX} PATH={CONDA_PREFIX}/bin:$PATH\n"
                + f"RUN mkdir -p /opt/mamba {CONDA_PREFIX} && echo 'eval \"$(micromamba shell hook -s bash)\" "
                + f"&& micromamba activate {CONDA_PREFIX}' >> /etc/bash.bashrc\n"
                + _chown_and_user(f"/opt/mamba {CONDA_PREFIX}")
                + f"COPY {env_file} /tmp/environment.yml\n"
                + f"RUN micromamba create -y -p {CONDA_PREFIX} -f /tmp/environment.yml && micromamba clean -a -y\n"
                + f"WORKDIR {WORKSPACE}\n")
    if spec.kind == "pip":
        return (f"FROM {py_image}\n" + _apt(spec.apt) + _USER_SETUP
                + f"ENV VIRTUAL_ENV={VENV} PATH={VENV}/bin:$PATH\n"
                + f"RUN mkdir -p {VENV}\n" + _chown_and_user(VENV)
                + f"RUN python -m venv {VENV}\nCOPY requirements.txt /tmp/requirements.txt\n"
                + "RUN pip install --no-cache-dir -r /tmp/requirements.txt\n"
                + f"WORKDIR {WORKSPACE}\n")
    # none
    return (f"FROM {py_image}\n" + _apt(spec.apt) + _USER_SETUP
            + 'USER ${LUMY_UID}:${LUMY_GID}\n' + f"WORKDIR {WORKSPACE}\n")


def exec_prefix(spec: EnvSpec) -> list[str]:
    """What to put in front of a command run in the container so the env is active."""
    if spec.kind == "conda":
        return ["micromamba", "run", "-p", CONDA_PREFIX]
    return []


def post_create(spec: EnvSpec) -> list[str]:
    """Commands run once in a fresh container (as the container user, in the workspace)."""
    if spec.kind == "uv":
        # Installs the project itself (editable) now that its source is mounted.
        return ["uv sync" + (" --frozen" if spec.frozen else "")]
    if spec.kind == "devcontainer":
        return _lifecycle((spec.devcontainer or {}).get("postCreateCommand"))
    return []


def post_start(spec: EnvSpec) -> list[str]:
    if spec.kind == "devcontainer":
        return _lifecycle((spec.devcontainer or {}).get("postStartCommand"))
    return []


def _lifecycle(value) -> list[str]:
    """devcontainer lifecycle command: string, argv list, or {name: either}."""
    import shlex
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [shlex.join(str(v) for v in value)]
    if isinstance(value, dict):
        return [c for v in value.values() for c in _lifecycle(v)]
    raise SpecError(f"unsupported lifecycle command: {value!r}")
