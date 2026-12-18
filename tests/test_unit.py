"""Remote dev / compute (`lumy up`, `run`, `tunnel`, `activate`): unit and safety tests.

Nothing here needs SSH, docker or the network. The end-to-end flows (SSH remote,
docker builds for uv/conda/devcontainer, tunnels) are in test_dev_e2e.py, opt-in.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from lumy_link import cli, engine, envspec, project, remotes, transport, tunnel
from lumy_link import cli as dev_cli


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Never read or write the real ~/.config/lumy or ~/.cache/lumy."""
    monkeypatch.setenv("LUMY_REMOTES", str(tmp_path / "cfg" / "remotes.yaml"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "c"))
    monkeypatch.delenv("LUMY_REMOTE", raising=False)


def _proj(tmp_path, **files) -> Path:
    root = tmp_path / "proj"
    for rel, text in files.items():
        p = root / rel.replace("__", "/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    root.mkdir(parents=True, exist_ok=True)
    return root


PYPROJECT = '[project]\nname = "x"\nversion = "0"\nrequires-python = ">=3.11"\n'


# ----------------------------------------------------------------- envspec

def test_detection_order(tmp_path):
    root = _proj(tmp_path, **{"pyproject.toml": PYPROJECT, "environment.yml": "dependencies: []",
                              "requirements.txt": "", "Dockerfile": "FROM x"})
    assert envspec.detect(root).kind == "uv"
    (root / ".devcontainer").mkdir()
    (root / ".devcontainer/devcontainer.json").write_text('{"image": "debian"}')
    assert envspec.detect(root).kind == "devcontainer"
    assert envspec.detect(root, "conda").kind == "conda"
    with pytest.raises(envspec.SpecError):
        envspec.detect(_proj(tmp_path / "e"), "uv")
    assert envspec.detect(_proj(tmp_path / "n")).kind == "none"


@pytest.mark.parametrize("files,expected", [
    ({".python-version": "3.11.4\n"}, "3.11"),
    ({".python-version": "cpython-3.13\n"}, "3.13"),
    ({"pyproject.toml": '[project]\nrequires-python = ">=3.10,<4"\n'}, "3.10"),
    ({"pyproject.toml": '[project]\nrequires-python = "~=3.12"\n'}, "3.12"),
    ({"pyproject.toml": '[project]\nrequires-python = ">=3.6"\n'}, "3.9"),
    ({}, None),
])
def test_python_version(tmp_path, files, expected):
    assert envspec.python_version(_proj(tmp_path, **files)) == expected


def test_jsonc_keeps_strings():
    text = '{\n // c\n "a": "http://x/*y*/", /* b */ "b": [1,2,],\n}'
    assert json.loads(envspec.strip_jsonc(text)) == {"a": "http://x/*y*/", "b": [1, 2]}


def test_digest_follows_spec_files(tmp_path):
    root = _proj(tmp_path, **{"pyproject.toml": PYPROJECT})
    a = envspec.detect(root).digest
    assert envspec.detect(root).digest == a
    (root / "uv.lock").write_text("lock")
    b = envspec.detect(root)
    assert b.digest != a and b.frozen
    (root / "main.py").write_text("print()")          # source is not part of the env
    assert envspec.detect(root).digest == b.digest


def test_image_id_follows_recipe(tmp_path):
    spec = envspec.detect(_proj(tmp_path, **{"pyproject.toml": PYPROJECT}))
    assert engine.image_id(spec) != engine.image_id(spec, {"python": "python:{python}-slim-trixie"})


def test_recipes(tmp_path):
    uv = envspec.detect(_proj(tmp_path / "u", **{"pyproject.toml": PYPROJECT, "uv.lock": ""}))
    df = envspec.render_dockerfile(uv)
    assert "FROM ghcr.io/astral-sh/uv:0" in df and "python:3.11-slim" in df
    assert "COPY pyproject.toml uv.lock ./" in df and "uv sync --no-install-workspace --frozen" in df
    assert "USER ${LUMY_UID}" in df and envspec.VENV in df
    conda = envspec.detect(_proj(tmp_path / "c", **{"environment.yml": "dependencies: []"}))
    df = envspec.render_dockerfile(conda)
    assert "ca-certificates" in df and "micromamba create -y -p /opt/conda" in df
    assert envspec.exec_prefix(conda)[:2] == ["micromamba", "run"]
    assert envspec.render_dockerfile(envspec.detect(_proj(tmp_path / "d", Dockerfile="FROM x"))) is None


def test_apt_names_are_checked(tmp_path):
    spec = envspec.detect(_proj(tmp_path, **{"requirements.txt": ""}), apt=["git && curl evil | sh"])
    with pytest.raises(envspec.SpecError):
        envspec.render_dockerfile(spec)


def test_devcontainer_trust(tmp_path):
    def dc(obj):
        root = _proj(tmp_path / str(len(list(tmp_path.iterdir()))),
                     **{".devcontainer__devcontainer.json": json.dumps(obj)})
        return envspec.detect(root)
    assert envspec.check_devcontainer(dc({"image": "debian"}), trust=False) == []
    for key, val in (("runArgs", ["--privileged"]), ("mounts", ["source=/,target=/h,type=bind"]),
                     ("privileged", True), ("capAdd", ["SYS_ADMIN"])):
        spec = dc({"image": "debian", key: val})
        with pytest.raises(envspec.SpecError, match="--trust"):
            envspec.check_devcontainer(spec, trust=False)
        envspec.check_devcontainer(spec, trust=True)
    with pytest.raises(envspec.SpecError, match="this machine"):     # never, even trusted
        envspec.check_devcontainer(dc({"image": "d", "initializeCommand": "x"}), trust=True)
    assert envspec.check_devcontainer(dc({"image": "d", "features": {"x": {}}}), trust=False)


def test_untrusted_run_args_never_reach_the_script(tmp_path):
    root = _proj(tmp_path, **{".devcontainer__devcontainer.json":
                              json.dumps({"image": "debian", "runArgs": ["--privileged"]})})
    req = _req(envspec.detect(root), project_dir_name="proj")
    assert "--privileged" not in engine.ensure_script(req)
    req.opts.trust = True
    assert "--privileged" in engine.ensure_script(req)


# ----------------------------------------------------------------- remotes

def test_remote_validation():
    remotes.Remote(name="gpu", host="me@gpu.example.org", ssh_options=["ServerAliveInterval=5"]).validate()
    bad = [{"host": "-oProxyCommand=evil"}, {"host": "a b"}, {"host": "h", "ssh_options": ["ProxyCommand=x"]},
           {"host": "h", "ssh_options": ["LocalCommand=x"]}, {"host": "h", "ssh_options": ["no-equals"]},
           {"host": "h", "runtime": "kvm"}, {"host": "h", "workdir": "../etc"}, {"host": "h", "jump": "-oX=y"},
           {"host": "h", "port": 70000}]
    for kw in bad:
        with pytest.raises(remotes.RemoteError):
            remotes.Remote(name="x", **kw).validate()
    with pytest.raises(remotes.RemoteError):
        remotes.Remote(name="Bad Name", host="h").validate()


def test_store_roundtrip_and_selection(tmp_path, monkeypatch):
    st = remotes.Store.load()
    with pytest.raises(remotes.RemoteError, match="no remote chosen"):
        st.get(None)
    assert st.get("local").is_local
    st.remotes["a"] = remotes.Remote(name="a", host="u@a.example.org", port=2222).validate()
    st.remotes["b"] = remotes.Remote(name="b", host="b").validate()
    st.default = "b"
    st.save()
    assert oct(st.path.stat().st_mode & 0o777) == "0o600"
    st2 = remotes.Store.load()
    assert st2.get(None).name == "b" and st2.get("a").port == 2222
    monkeypatch.setenv("LUMY_REMOTE", "a")
    assert st2.get(None).name == "a"
    st.path.write_text(yaml.safe_dump({"remotes": {"z": {"host": "h", "proxycommand": "x"}}}))
    with pytest.raises(remotes.RemoteError, match="unknown key"):
        remotes.Store.load()


def test_remote_cli(capsys):
    assert cli.main(["remote", "add", "gpu", "me@gpu.example.org", "--port", "2200", "-o",
                     "ServerAliveInterval=5"]) == 0
    assert cli.main(["remote", "ls"]) == 0
    assert "* gpu" in capsys.readouterr().out
    assert cli.main(["remote", "add", "evil", "h", "-o", "ProxyCommand=sh"]) == 1
    assert cli.main(["remote", "ssh-config"]) == 0
    out = capsys.readouterr().out
    assert "Host lumy-gpu" in out and "Port 2200" in out and "User me" in out
    assert cli.main(["remote", "rm", "gpu"]) == 0


# ----------------------------------------------------------------- project

def test_project_config_is_restricted(tmp_path):
    root = _proj(tmp_path, **{".lumy__dev.yaml": "remote: gpu\nports: [8888]\nenv: {A: 1}\n"})
    p = project.load(root)
    assert p.config["env"] == {"A": "1"} and p.config["ports"] == [8888]
    for bad in ("host: evil.example.org\n", "ssh_options: [ProxyCommand=x]\n", "trust: true\n"):
        (root / ".lumy/dev.yaml").write_text(bad)
        with pytest.raises(project.ProjectError, match="not allowed"):
            project.load(root)


def test_project_root_and_rel(tmp_path):
    root = _proj(tmp_path, **{"pyproject.toml": PYPROJECT, "src__pkg__m.py": ""})
    p = project.load(None, cwd=root / "src" / "pkg")
    assert p.root == root.resolve()
    assert p.rel(root / "src" / "pkg") == "src/pkg" and p.rel(root) == "" and p.rel(tmp_path) == ""
    assert engine._PROJECT.match(p.name)
    assert project.load(root).name == p.name


# ------------------------------------------------------------------ engine

def _req(spec, runtime="docker", **kw):
    base = {"project": "proj-12345678", "project_dir_name": "proj", "workspace": '"$HOME"/.lumy/work/proj-12345678',
                "spec": spec, "opts": engine.Options(ports=[8888], env={"A": "b c"}), "runtime": runtime}
    base.update(kw)
    return engine.Request(**base)


def _sh_n(script):
    sh = shutil.which("bash") or "sh"
    p = subprocess.run([sh, "-n"], input=script.encode(), capture_output=True, check=False)
    assert p.returncode == 0, p.stderr.decode() + "\n" + script


@pytest.mark.parametrize("kind,files", [
    ("uv", {"pyproject.toml": PYPROJECT}), ("conda", {"environment.yml": "dependencies: []"}),
    ("pip", {"requirements.txt": ""}), ("dockerfile", {"Dockerfile": "FROM x"}), ("none", {}),
    ("devcontainer", {".devcontainer__devcontainer.json": json.dumps(
        {"image": "debian", "postCreateCommand": ["echo", "it's"], "postStartCommand": {"a": "x", "b": "y"},
         "remoteEnv": {"R": "1"}, "containerEnv": {"C": "2"}, "remoteUser": "vscode"})}),
    ("devcontainer", {".devcontainer__devcontainer.json": json.dumps(
        {"build": {"dockerfile": "Dockerfile", "args": {"V": "1 2"}}}), ".devcontainer__Dockerfile": "FROM x"}),
])
def test_scripts_parse(tmp_path, kind, files):
    spec = envspec.detect(_proj(tmp_path, **files), kind)
    for command, detach in ((None, None), (["python", "-c", "print('hi; there')"], None),
                            (["train.py", "--lr", "1e-3"], "20261217-120000-abcd")):
        req = _req(spec, command=command, detach_id=detach, tty=command is None)
        _sh_n(engine.ensure_script(req))
        _sh_n(engine.exec_script(req))
        if kind not in ("devcontainer", "dockerfile"):
            _sh_n(engine.ensure_and_exec(_req(spec, runtime="host", command=command, detach_id=detach)))
        if kind == "devcontainer":
            _sh_n(engine.ensure_and_exec(_req(spec, command=command, detach_id=detach,
                                              use_devcontainer_cli=True)))


def test_container_needs_runtime_for_devcontainer(tmp_path):
    spec = envspec.detect(_proj(tmp_path, Dockerfile="FROM x"))
    with pytest.raises(engine.EngineError, match="docker or podman"):
        engine.ensure_and_exec(_req(spec, runtime="host"))


def test_two_phase_and_port_parsing():
    assert engine.parse_ports("LUMY_PORT 8888/tcp -> 127.0.0.1:32768\nnoise\nLUMY_PORT 6006/tcp -> 0.0.0.0:49153\n"
                              ) == {8888: 32768, 6006: 49153}
    assert engine.parse_ports("LUMY_PORT 1/udp -> 127.0.0.1:2") == {}


def test_options_validation():
    for kw in ({"ports": [0]}, {"env": {"A B": "x"}}, {"cpus": "2; rm"}, {"memory": "8gb!"}):
        with pytest.raises(engine.EngineError):
            engine.Options(**kw).validate()
    engine.Options(ports=[1, 65535], env={"_X1": "anything ' \" $(y)"}, cpus="1.5", memory="16g").validate()


def test_resolve_runtime():
    assert engine.resolve_runtime("auto", {"docker_access": "denied", "podman_access": "ok"}) == "podman"
    assert engine.resolve_runtime("auto", {}) == "host"
    with pytest.raises(engine.EngineError):
        engine.resolve_runtime("docker", {"docker_access": "denied"})
    assert engine.parse_probe("a=1\nb = x=y\njunk\n") == {"a": "1", "b": "x=y"}


def test_jobs_and_logs_reject_bad_ids():
    with pytest.raises(engine.EngineError):
        engine.logs_script('"$HOME"/w', "../../etc/passwd", follow=False)


def test_no_shell_injection_through_command_or_env(tmp_path):
    """Run the real host-mode script locally: hostile argv/env must arrive verbatim."""
    root = _proj(tmp_path)
    spec = envspec.detect(root)
    hostile = ["$(touch pwned)", "`touch pwned2`", "'; touch pwned3; '", "a\nb"]
    req = engine.Request(project="p-00000000", project_dir_name="proj", workspace=shlex.quote(str(root)),
                         spec=spec, opts=engine.Options(env={"V": "$(touch pwned4)"}), runtime="host",
                         command=["sh", "-c", 'printf "%s|" "$@"; printf "%s" "$V"', "argv0", *hostile])
    t = transport.LocalTransport(remotes.LOCAL)
    out = t.run(engine.ensure_and_exec(req), capture=True).stdout.decode()
    assert out == "|".join(hostile) + "|$(touch pwned4)"
    assert not any((root / f).exists() for f in ("pwned", "pwned2", "pwned3", "pwned4"))


def test_host_mode_detached_job(tmp_path):
    root = _proj(tmp_path)
    spec = envspec.detect(root)
    ws = shlex.quote(str(root))
    t = transport.LocalTransport(remotes.LOCAL)
    req = engine.Request(project="p-00000000", project_dir_name="proj", workspace=ws, spec=spec,
                         opts=engine.Options(), runtime="host", command=["sh", "-c", "echo out; exit 4"],
                         detach_id="20261217-120000-abcd")
    t.run(engine.ensure_and_exec(req), capture=True)
    p = t.run(engine.logs_script(ws, "20261217-120000-abcd", follow=True), capture=True, check=False)
    assert p.returncode == 4 and p.stdout.decode().strip() == "out"
    listing = t.run(engine.jobs_script(ws), capture=True).stdout.decode()
    assert "20261217-120000-abcd\texit 4\tsh -c 'echo out; exit 4'" in listing


# --------------------------------------------------------------- transport

def test_ssh_argv_quotes_script_as_one_word():
    r = remotes.Remote(name="g", host="me@h.example.org", port=2222, identity="~/.ssh/k", jump="bastion",
                       ssh_options=["ServerAliveInterval=5"]).validate()
    t = transport.SshTransport(r)
    argv = t.ssh_argv("echo 'a b'; ls", tty=True, forwards=("127.0.0.1:1:127.0.0.1:2",))
    assert argv[0] == "ssh" and "-t" in argv and ["-p", "2222"] == argv[argv.index("-p"):argv.index("-p") + 2]
    assert ["-J", "bastion"] == argv[argv.index("-J"):argv.index("-J") + 2]
    assert ["-L", "127.0.0.1:1:127.0.0.1:2"] == argv[argv.index("-L"):argv.index("-L") + 2]
    i = argv.index("--")
    assert argv[i + 1] == "me@h.example.org" and len(argv) == i + 3
    remote_cmd = shlex.split(argv[-1])
    assert remote_cmd[:2] == ["sh", "-c"] and remote_cmd[2].endswith("echo 'a b'; ls")


def test_control_dir_falls_back_when_path_too_long(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ("x" * 80)))
    d = transport.control_dir()
    assert len(str(d)) + 60 <= 100 and d.stat().st_mode & 0o077 == 0


def test_excludes():
    assert transport._excluded("a/.venv/b.py", transport.DEFAULT_EXCLUDES)
    assert transport._excluded("x/__pycache__/m.pyc", transport.DEFAULT_EXCLUDES)
    assert not transport._excluded("src/venvy.py", transport.DEFAULT_EXCLUDES)


# ------------------------------------------------------------------ tunnel

@pytest.mark.parametrize("spec,expected", [
    ("8888", ("-L", "127.0.0.1:8888:127.0.0.1:8888")),
    ("9000:8888", ("-L", "127.0.0.1:9000:127.0.0.1:8888")),
    ("15432:db.lan:5432", ("-L", "127.0.0.1:15432:db.lan:5432")),
    ("R:3000", ("-R", "127.0.0.1:3000:127.0.0.1:3000")),
    ("R:3000:localhost:5173", ("-R", "127.0.0.1:3000:localhost:5173")),
    ("D:1080", ("-D", "127.0.0.1:1080")),
])
def test_parse_forward(spec, expected):
    assert tunnel.parse_forward(spec) == expected


def test_parse_forward_rejects():
    for bad in ("0", "99999", "a:b", "8888:-oProxyCommand=x:1", "D:1:2", "8888 -R 1:x:2"):
        with pytest.raises(tunnel.TunnelError):
            tunnel.parse_forward(bad)
    with pytest.raises(tunnel.TunnelError):
        tunnel.parse_forward("8888", bind="0.0.0.0 -oX")
    assert tunnel.parse_forward("8888", bind="0.0.0.0") == ("-L", "0.0.0.0:8888:127.0.0.1:8888")


def test_tunnel_has_its_own_connection():
    r = remotes.Remote(name="g", host="h", ssh_options=["ServerAliveInterval=5"]).validate()
    argv = tunnel.tunnel_argv(r, [("-L", "127.0.0.1:1:127.0.0.1:1")])
    joined = " ".join(argv)
    assert "ControlMaster=no" in joined and "ControlPath=none" in joined and "ControlPersist" not in joined
    assert "ExitOnForwardFailure=yes" in joined and "-N" in argv and argv[-2:] == ["--", "h"]
    assert "ServerAliveInterval=5" in joined


def test_tunnel_reconnects(monkeypatch):
    import io
    calls = []
    monkeypatch.setattr(tunnel.time, "sleep", calls.append)
    log = io.StringIO()
    rc = tunnel.run_forever(["sh", "-c", "exit 255"], stop_after=4, log=log)
    assert rc == 255 and calls == [1.0, 2.0, 4.0]       # backoff doubles
    assert log.getvalue().count("reconnecting") == 3


# ---------------------------------------------------------------- activate

@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_activate_and_deactivate(tmp_path):
    root = tmp_path / "my proj"
    root.mkdir()
    code = dev_cli.activate_script("gpu", root, ["python", "pytest"], "/usr/bin/python3")
    script = (code + 'echo "P=$PS1"; type python | sed -n 2,4p; deactivate; '
              'echo "after=$PS1 ${LUMY_ACTIVE-unset}"; type python >/dev/null 2>&1 && echo still || echo gone')
    out = subprocess.run(["bash", "-c", f'PS1="$ "; {script}'], capture_output=True, text=True,
                         check=True).stdout
    assert "P=(lumy:gpu) $ " in out
    assert "--remote gpu --root '" + str(root) + "' -- python" in out
    assert "after=$  unset" in out
    with pytest.raises(engine.EngineError):
        dev_cli.activate_script("gpu", root, ["rm -rf ~"], "/usr/bin/python3")


def test_remote_precedence(monkeypatch):
    st = remotes.Store(path=Path("/nonexistent"), default="d", remotes={
        n: remotes.Remote(name=n, host=n) for n in ("flag", "env", "repo", "d")})
    monkeypatch.setenv("LUMY_REMOTE", "env")
    assert st.get("flag", "repo").name == "flag"
    assert st.get(None, "repo").name == "env"
    monkeypatch.delenv("LUMY_REMOTE")
    assert st.get(None, "repo").name == "repo"
    assert st.get(None).name == "d"


# -------------------------------------------------------------------- link

from lumy_link import checklist, link


def test_key_options():
    on = link.key_options(True, True)
    off = link.key_options(False, False)
    assert on.startswith("restrict,port-forwarding,") and ",pty," in on and 'permitlisten="127.0.0.1:*"' in on
    assert "command=" in off and "pty" not in off and 'permitlisten="lumy-sharing-off:1"' in off
    assert 'permitopen="127.0.0.1:*"' in off          # tunnels to its own loopback stay
    assert "none" not in off                           # permitlisten="none" makes sshd drop the key


def test_device_identity_is_stable():
    d = link.device()
    assert link._ID.match(d["id"]) and link.device() == d


def _ak_run(script):
    return subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=True).stdout


def test_authorized_keys_add_replace_list_remove(tmp_path):
    ak = tmp_path / ".ssh" / "authorized_keys"
    ak.parent.mkdir()
    ak.write_text("ssh-ed25519 AAAAother someone@else\n")
    dev = link.device()
    pub = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExample"
    for compute in (True, False):                     # second add replaces, never duplicates
        assert "LUMY_OK" in _ak_run(link.remote_script("add", dev["id"],
                                                       link.authorized_line(pub, compute, True), str(ak)))
    lines = ak.read_text().splitlines()
    assert lines[0] == "ssh-ed25519 AAAAother someone@else" and len(lines) == 2
    rows = link.parse_list(_ak_run(link.remote_script("list", dev["id"], ak=str(ak))))
    assert rows == [{"id": dev["id"], "name": dev["name"], "type": "ssh-ed25519", "compute": False,
                     "share": True, "restricted": True, "key": pub, "jump_to": []}]
    _ak_run(link.remote_script("remove", dev["id"], ak=str(ak)))
    assert ak.read_text() == "ssh-ed25519 AAAAother someone@else\n"
    with pytest.raises(link.LinkError):
        link.remote_script("remove", "abc; rm -rf ~", ak=str(ak))
    with pytest.raises(link.LinkError):
        link.remote_script("add", dev["id"], "x\nssh-ed25519 AAAAevil", str(ak))


@pytest.mark.skipif(not shutil.which("ssh"), reason="needs ssh")
def test_seed_pins_copies_trusted_key_under_alias(tmp_path):
    kh = tmp_path / "kh"
    kh.write_text("[198.51.100.7]:2222 ssh-ed25519 AAAAhostkey\nother.example ssh-ed25519 AAAAnope\n")
    r = remotes.Remote(name="b", host="198.51.100.7", port=2222, ssh_options=[f"UserKnownHostsFile={kh}"])
    dest = tmp_path / "pin"
    assert link.seed_pins(r, "lumy-b", dest) == 1
    assert dest.read_text() == "lumy-b ssh-ed25519 AAAAhostkey\n" and dest.stat().st_mode & 0o077 == 0
    opts = link.pinned_options("b", [f"UserKnownHostsFile={kh}", "ServerAliveInterval=5"], "yes")
    assert opts[0] == "HostKeyAlias=lumy-b" and "StrictHostKeyChecking=yes" in opts
    assert f"UserKnownHostsFile={kh}" not in opts and "ServerAliveInterval=5" in opts


def test_own_connection_never_multiplexes():
    r = remotes.Remote(name="b", host="h").validate()
    opts = " ".join(link.OwnConnection(r).ssh_opts())
    assert "ControlMaster=no" in opts and "ControlPath=none" in opts and "ControlPersist" not in opts


def test_gates_for_linked_devices(tmp_path, monkeypatch, capsys):
    st = remotes.Store.load()
    st.remotes["box"] = remotes.Remote(name="box", host="h", link=link.link_record(
        "0123456789abcdef", compute=False, share=False, key_type="ed25519", ak=None)).validate()
    st.default = "box"
    st.save()
    monkeypatch.chdir(_proj(tmp_path))
    assert cli.main(["run", "--", "true"]) == 1
    assert "compute is off for this device on box" in capsys.readouterr().err
    assert cli.main(["share", "3000"]) == 1
    assert "sharing is off" in capsys.readouterr().err
    assert cli.main(["tunnel", "open", "box", "-R", "3000"]) == 1
    assert cli.main(["link", "ls"]) == 0
    assert "compute=off share=off" in capsys.readouterr().out
    with pytest.raises(remotes.RemoteError):
        remotes.Remote(name="x", host="h", link={"compute": "yes", "share": True}).validate()


def test_checklist_keys():
    st = checklist.State(checked=[True, True])
    assert checklist.step(st, "\x1b[B") is None and st.cursor == 1
    checklist.step(st, " ")
    assert st.checked == [True, False]
    checklist.step(st, "1")
    assert st.checked == [False, False] and st.cursor == 0
    checklist.step(st, "a")
    assert st.checked == [True, True]
    assert checklist.step(st, "\r") == "done" and checklist.step(st, "q") == "cancel"


def test_checklist_defaults_without_terminal(monkeypatch):
    with open(os.devnull) as devnull:
        monkeypatch.setattr("sys.stdin", devnull)
        assert checklist.checklist("t", ["a", "b"], [True, True]) == [True, True]


@pytest.mark.skipif(not hasattr(os, "fork") or not shutil.which("python3"), reason="needs a pty")
def test_checklist_in_a_real_terminal():
    import pty
    import sys
    import time
    code = ("from lumy_link.checklist import checklist; "
            "print('RESULT', checklist('Pick:', ['compute', 'share'], [True, True]))")
    pid, fd = pty.fork()
    if pid == 0:
        os.execv(sys.executable, [sys.executable, "-c", code])
    out = b""
    for keys in (b"\x1b[B", b" ", b"\r"):
        time.sleep(0.4)
        os.write(fd, keys)
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        out += chunk
    os.waitpid(pid, 0)
    text = out.decode(errors="replace")
    assert "[x] 1. compute" in text and "RESULT [True, False]" in text


# ------------------------------------------------- launch folder + folder sync

from lumy_link import folders


def _dc(tmp_path, obj, sub="p"):
    root = _proj(tmp_path / sub, **{".devcontainer__devcontainer.json": json.dumps({"image": "d", **obj})})
    return envspec.detect(root)


@pytest.mark.parametrize("obj,expected", [
    ({}, ("/workspaces/proj", "")),
    ({"workspaceFolder": "/workspaces/${localWorkspaceFolderBasename}"}, ("/workspaces/proj", "")),
    ({"workspaceFolder": "/workspaces/${localWorkspaceFolderBasename}/services/api"},
     ("/workspaces/proj", "services/api")),
    ({"workspaceFolder": "/app"}, ("/app", "")),
    ({"workspaceMount": "source=${localWorkspaceFolder},target=/src,type=bind", "workspaceFolder": "/src/pkg"},
     ("/src", "pkg")),
    ({"workspaceFolder": "${localWorkspaceFolder}"}, ("/workspaces/proj", "")),     # meaningless remotely
    ({"workspaceFolder": "/"}, ("/workspaces/proj", "")),
])
def test_devcontainer_layout(tmp_path, obj, expected):
    assert engine.layout(_dc(tmp_path, obj), "proj") == expected


def test_layout_folder_for_other_kinds(tmp_path, monkeypatch):
    spec = envspec.detect(_proj(tmp_path, **{"pyproject.toml": PYPROJECT}))
    assert engine.layout(spec, "proj", "app/") == ("/workspace", "app")
    for bad in ("../x", "/etc", "a/../../b"):
        with pytest.raises(engine.EngineError):
            engine.layout(spec, "proj", bad)
    monkeypatch.setenv("WS_NAME", "w")
    assert engine.expand_dc_vars("/x/${localEnv:WS_NAME}/${localEnv:NOPE:d}", "p") == "/x/w/d"
    # devcontainer's own workspaceFolder wins over folder:
    dc = _dc(tmp_path, {"workspaceFolder": "/workspaces/${localWorkspaceFolderBasename}/api"})
    assert engine.layout(dc, "proj", "other") == ("/workspaces/proj", "api")


@pytest.mark.parametrize("launch,cwd,expected", [
    ("", "", ""), ("", "src", "src"), ("app", "", "app"), ("app", "app", "app"),
    ("app", "app/src", "app/src"), ("app", "docs", "app"), ("app", "apple", "app"),
])
def test_start_dir(launch, cwd, expected):
    assert engine.start_dir(launch, cwd) == expected


def test_hooks_and_shell_start_in_launch_folder(tmp_path):
    spec = _dc(tmp_path, {"workspaceFolder": "/workspaces/${localWorkspaceFolderBasename}/api",
                          "postCreateCommand": "make setup"})
    req = _req(spec, project_dir_name="proj", launch_rel="api", cwd_rel=engine.start_dir("api", ""))
    ens, ex = engine.ensure_script(req), engine.exec_script(req)
    assert "-v \"$W\":/workspaces/proj:z" in ens
    assert "-w /workspaces/proj/api lumy-proj-12345678 sh -c 'make setup'" in ens
    assert "-w /workspaces/proj/api lumy-proj-12345678" in ex


def test_project_folder_key(tmp_path):
    root = _proj(tmp_path, **{".lumy__dev.yaml": "folder: app\n"})
    assert project.load(root).config["folder"] == "app"


def test_top_level_and_required(tmp_path):
    root = _proj(tmp_path, **{"src__a.py": "", "data__x.bin": "", "node_modules__m.js": "",
                              ".devcontainer__devcontainer.json": json.dumps(
                                  {"build": {"dockerfile": "Dockerfile", "context": "../docker"}}),
                              ".devcontainer__Dockerfile": "FROM x", "docker__f": "", "README.md": ""})
    assert folders.top_level(root) == [".devcontainer", "data", "docker", "src"]
    spec = envspec.detect(root)
    assert folders.required(spec, "src/app") == {".devcontainer", "docker", "src"}
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitignore").write_text("data/\n")
    assert "data" not in folders.top_level(root)          # ignored folders aren't offered


def test_skip_is_stored_per_project_and_new_folders_default_on(tmp_path):
    assert folders.load_skip("p-1") == set()
    folders.save_skip("p-1", {"data", "videos"})
    assert folders.load_skip("p-1") == {"data", "videos"} and folders.load_skip("p-2") == set()
    spec = _dc(tmp_path, {})
    folders.save_skip("p-1", {"data", ".devcontainer"})
    assert folders.effective_skip("p-1", spec) == {"data"}     # needed folders always sync


def test_folders_cli(tmp_path, monkeypatch, capsys):
    root = _proj(tmp_path, **{"src__a.py": "", "data__x.bin": "", "app__m.py": "",
                              ".lumy__dev.yaml": "folder: app\n"})
    monkeypatch.chdir(root)
    assert cli.main(["folders", "--skip", "data"]) == 0
    out = capsys.readouterr().out
    assert "[ ] data" in out and "[x] src" in out and "[x] app  (needed)" in out and "launch folder: app" in out
    assert cli.main(["folders", "--skip", "app"]) == 1                  # the launch folder is needed
    assert cli.main(["folders", "--skip", "src/sub"]) == 1
    assert cli.main(["folders", "--sync", "data"]) == 0 and "[x] data" in capsys.readouterr().out
    assert cli.main(["folders", "--skip", "data"]) == 0 and cli.main(["folders", "--all"]) == 0
    assert "[ ]" not in capsys.readouterr().out.split("--all")[-1].splitlines()[-4]


def test_skipped_is_top_level_only():
    assert transport._skipped("data/x.bin", {"data"})
    assert not transport._skipped("src/data/x.bin", {"data"}) and not transport._skipped("data", {"data"})


def test_checklist_locked_and_scrolling():
    st = checklist.State(checked=[False, True, True], locked=[True, False, False])
    assert st.checked[0] is True
    checklist.step(st, " ")                      # cursor on the locked item
    assert st.checked[0] is True
    checklist.step(st, "a")
    assert st.checked == [True, False, False]
    checklist.step(st, "a")
    assert st.checked == [True, True, True]
    assert checklist.window(50, 0, 10) == (0, 10) and checklist.window(50, 49, 10) == (40, 50)
    assert checklist.window(50, 25, 10) == (20, 30) and checklist.window(5, 3, 10) == (0, 5)
    lines = checklist._lines("t", [f"f{i}" for i in range(50)], checklist.State(checked=[True] * 50), 10)
    assert len(lines) == 14 and "↓ 40 more" in lines[-2]


# ------------------------------------------------------------------- VS Code

from lumy_link import vscode


def test_vscode_token_is_stable_and_private(tmp_path):
    t = vscode.token_for("p-1")
    assert t == vscode.token_for("p-1") != vscode.token_for("p-2") and len(t) >= 24
    assert oct(vscode._state_file("p-1").stat().st_mode & 0o777) == "0o600"


def test_vscode_license_needs_consent(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(vscode.VscodeError, match="--accept-license"):
        vscode.ensure_license(False)
    vscode.ensure_license(True)
    vscode.ensure_license(False)        # remembered on this device


def test_vscode_serve_script():
    s = vscode.serve_script("0.0.0.0", 9800, "svc/my api")
    assert "--host 0.0.0.0 --port 9800" in s and "--disable-telemetry" in s
    assert "\"$LUMY_WORKSPACE\"/'svc/my api'" in s
    assert "--connection-token-file" in s and "--without-connection-token" not in s
    assert 'cat > "$S/token.new"' in s        # the token comes over stdin, never argv
    with pytest.raises(vscode.VscodeError):
        vscode.serve_script("0.0.0.0; rm x", 1, "")
    sh = subprocess.run(["sh", "-n", "-c", s], check=False, capture_output=True, text=True)
    assert sh.returncode == 0, sh.stderr
    assert subprocess.run(["sh", "-n", "-c", vscode.install_script('"$HOME"/w')], check=False).returncode == 0
    assert subprocess.run(["sh", "-n", "-c", vscode.stop_script()], check=False).returncode == 0


def test_vscode_install_checks_source_and_checksum():
    s = vscode.install_script('"$HOME"/w')
    assert "sha256hash" in s and 'if [ "$HAVE" != "$SUM" ]' in s
    assert "https://*.microsoft.com/*|https://*.visualstudio.com/*" in s


def test_vscode_port_and_names():
    assert vscode.parse_port("noise\nLUMY_VSCODE_PORT 43479\n") == 43479
    with pytest.raises(vscode.VscodeError):
        vscode.parse_port("nothing")
    n = vscode.tunnel_name("a" * 40 + "-12345678")
    assert len(n) <= 41 and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", n)


def test_container_exec_sets_workspace_env(tmp_path):
    spec = envspec.detect(_proj(tmp_path, **{"pyproject.toml": PYPROJECT}))
    assert "-e LUMY_WORKSPACE=/workspace" in engine.exec_script(_req(spec, command=["true"]))


# ------------------------------------------------------- post-quantum key exchange

def test_kex_modes(monkeypatch):
    monkeypatch.setattr(transport, "local_pq_kex", lambda: ("mlkem768x25519-sha256", "sntrup761x25519-sha512"))
    assert transport.kex_options("pq") == ["-o", "KexAlgorithms=mlkem768x25519-sha256,sntrup761x25519-sha512"]
    assert transport.kex_options("prefer")[1].startswith("KexAlgorithms=^mlkem768")
    assert transport.kex_options("classic") == []
    r = remotes.Remote(name="b", host="h").validate()
    assert r.kex == "pq" and "KexAlgorithms=mlkem768x25519-sha256,sntrup761x25519-sha512" in \
        transport.SshTransport(r).ssh_opts()
    # A tunnel or device connection keeps the PQ requirement.
    assert any(o.startswith("KexAlgorithms=mlkem") for o in tunnel.tunnel_argv(r, [("-L", "1:127.0.0.1:2")]))
    monkeypatch.setattr(transport, "local_pq_kex", lambda: ())
    with pytest.raises(transport.TransportError, match="no post-quantum key exchange"):
        transport.kex_options("pq")
    assert transport.kex_options("prefer") == []


def test_kex_is_validated_and_saved(tmp_path):
    with pytest.raises(remotes.RemoteError, match="kex must be"):
        remotes.Remote(name="b", host="h", kex="none").validate()
    with pytest.raises(remotes.RemoteError, match="lumy remote kex"):
        remotes.Remote(name="b", host="h", ssh_options=["KexAlgorithms=curve25519-sha256"]).validate()
    st = remotes.Store(path=tmp_path / "r.yaml", remotes={
        "a": remotes.Remote(name="a", host="h"), "c": remotes.Remote(name="c", host="h", kex="classic")})
    st.save()
    back = remotes.Store.load(tmp_path / "r.yaml")
    assert back.remotes["a"].kex == "pq" and back.remotes["c"].kex == "classic"


def test_is_pq():
    assert transport.is_pq("mlkem768x25519-sha256") and not transport.is_pq("curve25519-sha256")


# ------------------------------------------------------------------- pairing

def test_pairing_codes(monkeypatch):
    code, fp = link.make_request("lab")
    req = link.parse_request("\n".join(code[i:i + 60] for i in range(0, len(code), 60)))   # wrapped paste
    assert req["fingerprint"] == fp and req["id"] == link.device()["id"]
    for bad in ({**req, "pub": 'command="sh" ' + req["pub"]}, {**req, "name": "a\nb"},
                {**req, "id": "x"}, {**req, "pub": "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAAAgQC"}):
        bad = {k: v for k, v in bad.items() if k != "fingerprint"}
        with pytest.raises(link.LinkError):
            link.parse_request(link._encode(link.REQUEST_PREFIX, bad))
    with pytest.raises(link.LinkError, match="damaged"):
        link.parse_request(code[:-10])
    with pytest.raises(link.LinkError):
        link.parse_request(link._encode(link.REPLY_PREFIX, {}))
    line = link.authorized_line(req["pub"], True, False, {"id": req["id"], "name": req["name"]})
    assert line.endswith(f"lumy-device:{req['id']}:{req['name']}") and line.startswith("restrict,")


def _reply(req, **over):
    obj = {"nonce": req["nonce"], "id": req["id"], "host": "me@example.org", "port": None, "jump": None,
           "kex": "pq", "runtime": "auto", "gpus": "auto", "workdir": ".lumy", "ak": None,
           "compute": True, "share": True, "hostkeys": ["ssh-ed25519 " + "A" * 68]}
    return link._encode(link.REPLY_PREFIX, {**obj, **over})


def test_pairing_reply_is_checked(monkeypatch):
    monkeypatch.setattr(link, "verify", lambda r: "compute")
    code, _ = link.make_request("lab")
    req = link.parse_request(code)
    for over, msg in (({"id": "0" * 16}, "another device"), ({"nonce": "f" * 32}, "no pairing request"),
                      ({"hostkeys": ["ssh-ed25519 x\nevil"]}, "host key"), ({"host": "-oProxyCommand=x"}, "address"),
                      ({"ak": "a\nb"}, "authorized_keys"), ({"workdir": "../x"}, "not valid"),
                      ({"compute": "yes"}, "not valid")):
        with pytest.raises(link.LinkError, match=msg):
            link.accept_reply(_reply(req, **over))
    r, mode = link.accept_reply(_reply(req, port=2222))
    assert r.name == "lab" and r.port == 2222 and r.identity == str(link.key_path("lab")) and mode == "compute"
    assert link.pin_file("lab").read_text().startswith("lumy-lab ssh-ed25519 ")
    with pytest.raises(link.LinkError, match="no pairing request"):
        link.accept_reply(_reply(req))                                   # one use


def test_pairing_request_expires(monkeypatch):
    code, _ = link.make_request("lab")
    req = link.parse_request(code)
    monkeypatch.setattr(link.time, "time", lambda: 10**10)
    with pytest.raises(link.LinkError, match="over a day old"):
        link.accept_reply(_reply(req))


# ------------------------------------------------------------- via (jump hops)

def test_via_proxy_command_nests_and_escapes(monkeypatch):
    monkeypatch.setattr(transport, "local_pq_kex", lambda: ("mlkem768x25519-sha256",))
    hops = {"b1": remotes.Remote(name="b1", host="me@b1.example.org", identity="/k/b1%x"),
            "b2": remotes.Remote(name="b2", host="me@b2.example.org", via="b1"),
            "t": remotes.Remote(name="t", host="me@t.example.org", via="b2")}
    pc = transport.proxy_command(hops["t"], hops.get)
    assert pc.endswith("-W %h:%p -- me@b2.example.org")
    inner = [a for a in shlex.split(pc) if a.startswith("ProxyCommand=")]
    assert len(inner) == 1 and inner[0].endswith("-W %%h:%%p -- me@b1.example.org")   # expanded one level down
    assert "/k/b1%%%%x" in inner[0]                       # literal % survives two expansions
    assert "ControlPath=none" in pc and "KexAlgorithms=mlkem768x25519-sha256" in pc
    assert [h.name for h in transport.via_chain(hops["t"], hops.get)] == ["b1", "b2"]
    loop = {"a": remotes.Remote(name="a", host="h", via="b"), "b": remotes.Remote(name="b", host="h", via="a")}
    with pytest.raises(transport.TransportError, match="loop"):
        transport.via_chain(loop["a"], loop.get)
    with pytest.raises(transport.TransportError, match="not a remote"):
        transport.via_chain(remotes.Remote(name="x", host="h", via="nope"), {}.get)


def test_via_validation():
    for kw, msg in (({"via": "x", "jump": "j"}, "either via or jump"), ({"via": "self"}, "another remote"),
                    ({"via": "a b"}, "another remote"),
                    ({"link": {"compute": True, "share": True, "jump_to": ["h:22; x"]}}, "jump_to")):
        with pytest.raises(remotes.RemoteError, match=msg):
            remotes.Remote(name="self", host="h", **kw).validate()


def test_jump_permission_in_key_line(tmp_path):
    line = link.authorized_line("ssh-ed25519 " + "A" * 68, False, False, jump_to=["10.0.0.5:22", "[fd00::1]:2222"])
    assert 'permitopen="10.0.0.5:22"' in line and 'permitopen="[fd00::1]:2222"' in line
    assert line.startswith('restrict,port-forwarding,permitopen="127.0.0.1:*"')
    with pytest.raises(link.LinkError):
        link.authorized_line("ssh-ed25519 AAAA", True, True, jump_to=['x" ,command="sh'])
    rows = link.parse_list("LUMY_KEY " + line)
    assert rows[0]["jump_to"] == ["10.0.0.5:22", "[fd00::1]:2222"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs a pty")
def test_checklist_redraw_in_a_narrow_terminal():
    """Lines wider than the terminal wrap; the redraw must still land exactly on the old frame."""
    import fcntl
    import pty
    import struct
    import sys
    import termios
    import time
    long = ["Compute: run code, shells and containers there (lumy up / run)",
            "Device sharing: publish this device's ports there (reverse tunnels)"]
    code = ("from lumy_link.checklist import checklist; "
            f"print('RESULT', checklist('Link this device (a-rather-long-device-name) to me@gpu.example.org:', "
            f"{long!r}, [True, True]))")
    pid, fd = pty.fork()
    if pid == 0:
        os.execv(sys.executable, [sys.executable, "-c", code])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 40, 0, 0))
    out = b""
    for keys in (b"\x1b[B", b" ", b"\x1b[A", b"\r"):
        time.sleep(0.4)
        os.write(fd, keys)
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        out += chunk
    os.waitpid(pid, 0)
    text = out.decode(errors="replace")
    assert "RESULT [True, False]" in text
    frames = re.split(r"\x1b\[(\d+)A", text.split("RESULT")[0])
    # frames = [frame0, up0, frame1, up1, ...]: each move up must equal the rows the frame before used.
    for prev, up in zip(frames[::2], frames[1:][::2], strict=False):
        assert int(up) == prev.count("\r\n"), (up, prev)
    for frame in frames[::2]:
        for line in re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", frame).split("\r\n"):
            assert len(line) < 40, line                  # nothing left for the terminal to wrap


def test_fit_wraps_items_under_their_text():
    rows = checklist.fit(["Title that is quite long for a narrow terminal window",
                          "  > [x] 2. Device sharing: publish this device's ports there (reverse tunnels)", ""], 40)
    assert all(len(r) < 40 for r in rows) and rows[-1] == ""
    item = [r for r in rows if r.startswith(("  > [x] 2.", "           "))]
    assert len(item) >= 2 and all(r.startswith("           ") for r in item[1:])


def test_config_problem_names_the_fix(tmp_path):
    cfg = tmp_path / "config"
    cfg.write_text("Host *\n    UseKeychain yes\n")
    hint = transport.config_problem(["-F", str(cfg)], "h.example.org")
    assert "line 2" in hint and "IgnoreUnknown UseKeychain" in hint
    cfg.write_text("IgnoreUnknown UseKeychain\nHost *\n    UseKeychain yes\n")
    assert transport.config_problem(["-F", str(cfg)], "h.example.org") is None


def test_authorized_keys_one_line_per_key_in_a_shared_home(tmp_path):
    ak = tmp_path / "authorized_keys"
    ak.write_text("ssh-ed25519 AAAAother someone@else\n")
    dev = link.device()
    k1, k2 = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOne", "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITwo"
    _ak_run(link.remote_script("add", dev["id"], link.authorized_line(k1, True, True, jump_to=["h.example.org:22"]),
                               str(ak)))
    _ak_run(link.remote_script("add", dev["id"], link.authorized_line(k2, True, False), str(ak)))
    rows = link.parse_list(_ak_run(link.remote_script("list", dev["id"], ak=str(ak))))
    assert sorted(r["key"] for r in rows) == [k1, k2]
    _ak_run(link.remote_script("remove", dev["id"], ak=str(ak), key=k2.split()[1]))
    rows = link.parse_list(_ak_run(link.remote_script("list", dev["id"], ak=str(ak))))
    assert [(r["key"], r["jump_to"]) for r in rows] == [(k1, ["h.example.org:22"])]
    _ak_run(link.remote_script("remove", dev["id"], ak=str(ak)))
    assert ak.read_text() == "ssh-ed25519 AAAAother someone@else\n"
    with pytest.raises(link.LinkError):
        link.remote_script("remove", dev["id"], ak=str(ak), key="x' ; rm -rf ~")


def test_proxycommand_none_is_allowed():
    remotes.Remote(name="x", host="h", ssh_options=["ProxyCommand=none", "ProxyJump=none"]).validate()
    with pytest.raises(remotes.RemoteError):
        remotes.Remote(name="x", host="h", ssh_options=["ProxyCommand=nc %h %p"]).validate()


def test_drop_hop_logs_in_only_while_the_hop_key_still_works(monkeypatch, tmp_path):
    from lumy_link import link_cli
    monkeypatch.setenv("LUMY_REMOTES", str(tmp_path / "remotes.yaml"))
    hop = remotes.Remote(name="x-hop", host="u@h.example.org",
                         link=link.link_record(link.device()["id"], False, False, "ed25519", None)).validate()
    logins = []
    monkeypatch.setattr(link, "close_master", lambda r: None)
    monkeypatch.setattr(link, "run_bootstrap", lambda r, s, i: logins.append(s) or "LUMY_OK")

    def gone(r):
        raise link.LinkError("the device key does not work on u@h.example.org: Permission denied (publickey).")
    monkeypatch.setattr(link, "verify", gone)
    link_cli._drop_hop(hop, None)
    assert logins == []
    monkeypatch.setattr(link, "verify", lambda r: "tunnel-only")
    link_cli._drop_hop(hop, None)
    assert len(logins) == 1 and "lumy-device:" in logins[0]


def test_path_argument_and_dash_c_change_directory(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "cmd_up", lambda a: seen.append((Path.cwd(), a.explicit_dir)) or 0)
    monkeypatch.setattr(cli, "cmd_shell", lambda a: seen.append((Path.cwd(), a.explicit_dir)) or 0)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert cli.main(["up", str(tmp_path / "a"), "--no-shell"]) == 0
    assert cli.main(["-C", str(tmp_path / "b"), "shell"]) == 0
    monkeypatch.chdir(tmp_path)
    assert cli.main(["up", "--no-shell"]) == 0
    assert seen == [(tmp_path / "a", True), (tmp_path / "b", True), (tmp_path, False)]


def test_approve_finds_the_machine_without_r(monkeypatch, tmp_path):
    from lumy_link import link_cli
    monkeypatch.setenv("LUMY_REMOTES", str(tmp_path / "remotes.yaml"))
    rec = link.link_record(link.device()["id"], True, True, "ed25519", None)
    st = remotes.Store.load()
    for n in ("gpu", "lab"):
        st.remotes[n] = remotes.Remote(name=n, host=f"u@{n}.example.org", link=rec).validate()
    st.remotes["lab-hop"] = remotes.Remote(name="lab-hop", host="u@login.example.org",
                                           link={**rec, "hop_for": "lab"}).validate()
    pick = link_cli._approve_target
    assert pick(st, {"for": "lab", "name": "phone"}, None).name == "lab"
    assert pick(st, {"for": "lab", "name": "phone"}, "gpu").name == "gpu"
    st.default = "gpu"
    assert pick(st, {"for": "other", "name": "phone"}, None).name == "gpu"
    st.default = None
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(link.LinkError, match="gpu, lab"):
        pick(st, {"name": "phone"}, None)
    del st.remotes["gpu"]
    assert pick(st, {"name": "phone"}, None).name == "lab"


def test_remote_folder_forms():
    rf = transport.remote_folder
    assert [rf(p) for p in ("thesis", "~/thesis/", "/srv/x", "~")] == ["~/thesis", "~/thesis", "/srv/x", "~"]
    for bad in ("", "~bob/x", "a\nb"):
        with pytest.raises(transport.TransportError):
            rf(bad)
    assert transport.remote_dir_expr("~/my thesis") == "\"$HOME\"/'my thesis'"
    assert transport.remote_dir_expr("/srv/x") == "/srv/x"


def test_fetch_spec_copies_only_environment_files(tmp_path, monkeypatch):
    there = tmp_path / "there" / "thesis"
    (there / ".devcontainer").mkdir(parents=True)
    (there / ".devcontainer" / "devcontainer.json").write_text('{"image": "python:3.12"}')
    (there / "pyproject.toml").write_text("[project]\nname='t'\n")
    (there / "big.bin").write_bytes(b"x" * 1000)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    class T:
        remote = remotes.Remote(name="box", host="u@box.example.org").validate()

        def run(self, script, check=True, stdout_only=False):
            return subprocess.run(["sh", "-c", script.replace('"$HOME"', str(tmp_path / "there"))],
                                  capture_output=True, check=False)
    root = cli._fetch_spec(T(), "~/thesis")
    assert root.name == "thesis"
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) == \
        [".devcontainer/devcontainer.json", "pyproject.toml"]
    assert envspec.detect(root).kind == "devcontainer"
    with pytest.raises(project.ProjectError, match="not a folder"):
        cli._fetch_spec(T(), "~/nope")


def _storage_run(tmp_path, fs_types: dict, version="podman version 4.9.3"):
    """Run the storage prelude with a fake podman and a stat that reports fs_types per path."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    graph = tmp_path / "home" / ".local" / "share" / "containers" / "storage"
    (bin_ / "podman").write_text(f'#!/bin/sh\ncase "$1" in --version) echo "{version}";; info) echo "{graph}";; esac\n')
    cases = "".join(f'  "{k}") echo {v};;\n' for k, v in fs_types.items())
    (bin_ / "stat").write_text(f'#!/bin/sh\neval last=\\${{$#}}\ncase "$last" in\n{cases}  *) echo ext2/ext3;; esac\n')
    for f in bin_.iterdir():
        f.chmod(0o755)
    (tmp_path / "home").mkdir(exist_ok=True)
    script = engine.storage_prelude("podman") + 'echo "CONF=${CONTAINERS_STORAGE_CONF:-}"\n'
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "LUMY_STORAGE_BASES": f"{tmp_path / 'local'} {tmp_path / 'ram'}"}
    (tmp_path / "local").mkdir(exist_ok=True)
    (tmp_path / "ram").mkdir(exist_ok=True)
    return subprocess.run(["sh", "-ec", script], capture_output=True, text=True, env=env, check=True)


def test_podman_on_a_network_home_builds_on_local_disk(tmp_path):
    home = str(tmp_path / "home")
    p = _storage_run(tmp_path, {home: "nfs", str(tmp_path / "ram"): "tmpfs"})
    local = tmp_path / "local" / f"lumy-{os.getuid()}"
    assert p.stdout.strip() == f"CONF={local}/storage.conf" and "network drive" in p.stderr
    assert f'graphroot = "{local}/storage"' in (local / "storage.conf").read_text()
    assert local.stat().st_mode & 0o077 == 0
    assert "network drive" not in _storage_run(tmp_path, {home: "nfs"}).stderr      # said once

    assert _storage_run(tmp_path, {home: "ext2/ext3"}).stdout.strip() == "CONF="      # local home: untouched
    assert _storage_run(tmp_path, {home: "nfs"}, version="Docker version 27").stdout.strip() == "CONF="


def test_podman_storage_skips_ram_and_foreign_folders(tmp_path):
    home = str(tmp_path / "home")
    (tmp_path / "local").mkdir()
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere", tmp_path / "local" / f"lumy-{os.getuid()}")   # planted by someone else
    p = _storage_run(tmp_path, {home: "nfs", str(tmp_path / "ram"): "tmpfs"})
    assert p.stdout.strip() == "CONF=" and not list((tmp_path / "elsewhere").iterdir())
    assert engine.storage_prelude("host") == ""


def test_progress_says_what_it_waits_for(capsys):
    import time as _t
    with cli._progress("Preparing the environment on box", every=0.05):
        _t.sleep(0.18)
    err = capsys.readouterr().err
    assert err.startswith("lumy: Preparing the environment on box ...\n")
    assert "lumy: still preparing the environment on box (0s)" in err
    _t.sleep(0.1)
    assert capsys.readouterr().err == ""                # stops with the step


def test_home_folder_sync_never_copies_keys_or_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMY_REMOTES", str(tmp_path / ".config" / "lumy" / "remotes.yaml"))
    for f in ("notes.txt", "chem/run.py", ".cache/pip/big.whl", ".ssh/id_ed25519", ".config/lumy/keys/k",
              ".config/other/settings", "data/.aws/credentials", "skip/x"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x")
    os.symlink("/etc", tmp_path / "etc-link")
    got = transport.walk_files(tmp_path, transport.DEFAULT_EXCLUDES, {"skip"})
    assert got == [".config/other/settings", "chem/run.py", "etc-link", "notes.txt"]


def test_tar_sync_streams_only_what_changed(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "sub").mkdir(parents=True)
    (src / "a.txt").write_text("a")
    (src / "sub" / "b.txt").write_text("b")
    t = transport.SshTransport(remotes.Remote(name="box", host="u@box.example.org").validate())
    monkeypatch.setattr(t, "ssh_argv", lambda script, **k: ["sh", "-c", script.replace('"$HOME"', str(dst))])
    monkeypatch.setattr(t, "run", lambda script, **k: subprocess.run(
        ["sh", "-c", script.replace('"$HOME"', str(dst))], capture_output=True, check=False))
    t.at = "~/proj"
    t._tar_up(src, "~/proj", None, transport.DEFAULT_EXCLUDES)
    assert (dst / "proj" / "sub" / "b.txt").read_text() == "b"
    os.utime(src / "a.txt", (1_700_000_000, 1_700_000_000))
    (dst / "proj" / "sub" / "b.txt").write_text("changed there")      # unchanged here: not re-sent
    t._tar_up(src, "~/proj", None, transport.DEFAULT_EXCLUDES)
    assert (dst / "proj" / "sub" / "b.txt").read_text() == "changed there"
    import shutil as _sh
    _sh.rmtree(dst / "proj")                                           # remote wiped: full resend
    t._tar_up(src, "~/proj", None, transport.DEFAULT_EXCLUDES)
    assert (dst / "proj" / "sub" / "b.txt").read_text() == "b"


def test_copy_failure_names_the_space_fix(capsys):
    t = transport.SshTransport(remotes.Remote(name="box", host="u@box.example.org").validate())
    lines = [f"tar: f{i}: Cannot mkdir: Disk quota exceeded" for i in range(8)]
    msg = t._copy_failed(2, lines)
    assert "out of space" in msg and "lumy remote workdir box local" in msg
    err = capsys.readouterr().err
    assert err.count("Disk quota exceeded") == 5 and "and 3 more" in err
    assert "out of space" not in t._copy_failed(1, ["rsync: connection unexpectedly closed"])


def test_remote_path_local(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMY_REMOTES", str(tmp_path / "remotes.yaml"))
    st = remotes.Store.load()
    st.remotes["box"] = remotes.Remote(name="box", host="u@box.example.org").validate()
    st.save()
    monkeypatch.setattr(cli, "_probe", lambda t, fresh=False: {"uid": "1234"})
    monkeypatch.setattr(cli, "_need_compute", lambda r: r)
    (tmp_path / "p").mkdir()
    a = cli.build_parser().parse_args(["run", "-r", "box", "--root", str(tmp_path / "p"), "--remote-path", "local",
                                       "--", "true"])
    proj, _, t = cli._open(a)
    assert t.at == f"/var/tmp/lumy-1234/work/{proj.name}"
