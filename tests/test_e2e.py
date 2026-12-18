"""End to end over real SSH with docker: opt in with LUMY_DEV_E2E=1.

Starts a throwaway sshd on 127.0.0.1 (random port, fresh host and client keys,
key-only, this user only), registers it as a remote, and drives `lumy` the way a
user would: up, run, shell, detached job + logs, pull, rebuild on a lockfile
change, port publishing + tunnel, down. Needs sshd, docker, rsync, uv and
network access for image pulls / PyPI. Takes ~1 minute on a warm cache.
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("LUMY_DEV_E2E") != "1", reason="set LUMY_DEV_E2E=1")

SSHD = shutil.which("sshd") or "/usr/sbin/sshd"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sshd(monkeypatch, force_command: bool):
    for tool in ("rsync", "ssh-keygen"):
        if not shutil.which(tool):
            pytest.skip(f"needs {tool}")
    if not Path(SSHD).exists():
        pytest.skip("needs sshd")
    # Short base path: ControlMaster sockets have a ~104 byte limit.
    d = Path(subprocess.check_output(["mktemp", "-d", "/tmp/lumy-e2e.XXXX"], text=True).strip())
    for k in ("hostkey", "clientkey"):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / k)], check=True)
    shutil.copy(d / "clientkey.pub", d / "authorized_keys")
    port = _free_port()
    # Hosts whose shell profile exports an egress proxy would leak it into builds; a
    # ForceCommand strips it. It also overrides per-key command=, so link tests go without.
    force = ('ForceCommand env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy '
             '/bin/sh -c "$SSH_ORIGINAL_COMMAND"\n') if force_command else ""
    (d / "sshd_config").write_text(f"""Port {port}
ListenAddress 127.0.0.1
HostKey {d}/hostkey
AuthorizedKeysFile {d}/authorized_keys
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password
UsePAM no
StrictModes no
PidFile {d}/sshd.pid
{force}""")
    subprocess.run([SSHD, "-f", str(d / "sshd_config"), "-E", str(d / "sshd.log")], check=True)
    hostkey = (d / "hostkey.pub").read_text().split()[:2]
    (d / "known_hosts").write_text(f"[127.0.0.1]:{port} {' '.join(hostkey)}\n")
    for v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "LUMY_REMOTE"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LUMY_REMOTES", str(d / "cfg" / "remotes.yaml"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(d / "c"))
    time.sleep(0.5)
    return d, port


def _stop_sshd(d: Path) -> None:
    if (d / "sshd.pid").exists():
        subprocess.run(["kill", (d / "sshd.pid").read_text().strip()], check=False)
    shutil.rmtree(d, ignore_errors=True)     # throwaway keys, workspaces, VS Code downloads


def _user() -> str:
    return os.environ.get("USER") or subprocess.check_output(["id", "-un"], text=True).strip()


@pytest.fixture
def box(monkeypatch):
    for tool in ("docker", "uv"):
        if not shutil.which(tool):
            pytest.skip(f"needs {tool}")
    d, port = _sshd(monkeypatch, force_command=True)
    state = {"projects": []}
    yield d, port, state
    for proj in state["projects"]:            # containers + images the test made
        lumy(proj, "down", "--rm", check=False)
    subprocess.run(["ssh", "-O", "exit", "-o", f"ControlPath={d}/c/lumy/ssh/%C", "-p", str(port),
                    f"{_user()}@127.0.0.1"], capture_output=True, check=False)
    _stop_sshd(d)


@pytest.fixture
def plain_box(monkeypatch):
    d, port = _sshd(monkeypatch, force_command=False)
    yield d, port
    _stop_sshd(d)


def lumy(cwd, *args, check=True, input=None, env=None):
    p = subprocess.run([sys.executable, "-m", "lumy_link.cli", *args], cwd=cwd, capture_output=True, text=True,
                       input=input, check=False, env={**os.environ, **(env or {})})
    if check and p.returncode != 0:
        raise AssertionError(f"lumy {' '.join(args)} -> {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def test_uv_project_over_ssh(box):
    d, port, state = box
    lumy(d, "remote", "add", "box", f"{_user()}@127.0.0.1", "--port", str(port), "--identity",
         str(d / "clientkey"), "--workdir", str(d / "remote"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "-o", "StrictHostKeyChecking=yes")
    check = lumy(d, "remote", "check").stdout
    assert "runtime: docker" in check and "(post-quantum hybrid)" in check

    proj = d / "proj"
    (proj / "src" / "demo").mkdir(parents=True)
    state["projects"].append(proj)
    (proj / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\nrequires-python = ">=3.12"\ndependencies = ["six"]\n'
        '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n')
    (proj / "src" / "demo" / "__init__.py").write_text('def hi():\n    return "hi"\n')
    (proj / ".gitignore").write_text(".venv/\n.lumy/\n")
    subprocess.run(["uv", "lock", "-q"], cwd=proj, check=True)
    subprocess.run(["git", "init", "-q"], cwd=proj, check=True)

    lumy(proj, "up", "--no-shell")
    out = lumy(proj / "src", "run", "--", "python", "-c",
               "import demo, six, sys, os; print(demo.hi(), sys.prefix, os.getcwd())").stdout
    assert out.split() == ["hi", "/opt/venv", "/workspace/src"]
    assert lumy(proj, "run", "--", "sh", "-c", "exit 3", check=False).returncode == 3
    assert "/opt/venv" in lumy(proj, "shell", input="echo $VIRTUAL_ENV\nexit\n").stdout
    # stdin reaches the user's command, not the probe / sync / ensure steps before it
    assert lumy(proj, "run", "--", "cat", input="piped data\n").stdout == "piped data\n"

    job = lumy(proj, "run", "-d", "--", "sh", "-c", "mkdir -p out && echo 42 > out/r.txt").stdout.strip()
    assert lumy(proj, "logs", job, "-f").returncode == 0
    lumy(proj, "pull", "out")
    assert (proj / "out" / "r.txt").read_text().strip() == "42"

    text = (proj / "pyproject.toml").read_text().replace('["six"]', '["six", "idna"]')
    (proj / "pyproject.toml").write_text(text)
    subprocess.run(["uv", "lock", "-q"], cwd=proj, check=True)
    p = lumy(proj, "run", "--", "python", "-c", "import idna; print('ok')")
    assert "ok" in p.stdout and "recreating" in p.stderr

    lumy(proj, "run", "-p", "8765", "-d", "--", "python", "-m", "http.server", "8765")
    time.sleep(2)
    ports = lumy(proj, "ports").stdout
    assert ports.startswith("8765")
    remote_port = int(ports.split(":")[-1])
    assert lumy(proj, "run", "--", "true").stderr.count("recreating") == 0   # ports are sticky
    local = _free_port()
    lumy(proj, "tunnel", "open", "box", "-L", f"{local}:{remote_port}", "--background", "--name", "e2e")
    try:
        for _ in range(20):
            try:
                body = urllib.request.urlopen(f"http://127.0.0.1:{local}/", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)
        assert b"Directory listing" in body
    finally:
        lumy(proj, "tunnel", "stop", "e2e")
    assert "lumy-proj" in lumy(proj, "status").stdout


def test_link_device(plain_box):
    """Pair once with the normal login key, then the device key alone, limited by the server."""
    d, port = plain_box
    lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "box", "--port", str(port),
         "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "--authorized-keys", str(d / "authorized_keys"), "--runtime", "host", "--workdir", str(d / "w"))
    ak = (d / "authorized_keys").read_text()
    assert "restrict,port-forwarding" in ak and "lumy-device:" in ak
    assert "HostKeyAlias=lumy-box" in (d / "cfg" / "remotes.yaml").read_text()

    proj = d / "proj"
    proj.mkdir()
    assert lumy(proj, "run", "--", "echo", "computed").stdout.strip() == "computed"

    # Turn compute and sharing off: the CLI refuses, and so does the server.
    lumy(d, "link", "edit", "box", "--no-compute", "--no-share")
    assert "compute is off" in lumy(proj, "run", "--", "true", check=False).stderr
    key = next(p for p in (d / "cfg" / "keys").iterdir() if not p.name.endswith(".pub"))
    ssh = ["ssh", "-p", str(port), "-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "HostKeyAlias=lumy-box",
           "-o", f"UserKnownHostsFile={d}/cfg/known_hosts/box", "-o", "StrictHostKeyChecking=yes",
           "-o", "BatchMode=yes", "-o", "ControlPath=none"]
    p = subprocess.run([*ssh, f"{_user()}@127.0.0.1", "id"], capture_output=True, text=True, check=False)
    assert p.returncode == 1 and "compute is off" in p.stderr
    p = subprocess.run([*ssh, "-N", "-o", "ExitOnForwardFailure=yes", "-R", "127.0.0.1:0:127.0.0.1:22",
                        f"{_user()}@127.0.0.1"], capture_output=True, text=True, check=False, timeout=10)
    assert p.returncode == 255 and "forwarding failed" in p.stderr

    # Tunnels to the remote's loopback still work.
    local = _free_port()
    lumy(d, "tunnel", "open", "box", "-L", f"{local}:{port}", "--background", "--name", "t")
    try:
        time.sleep(1.5)
        with socket.create_connection(("127.0.0.1", local), timeout=5) as s:
            assert s.recv(7) == b"SSH-2.0"
    finally:
        lumy(d, "tunnel", "stop", "t")

    # Back on through a normal login, then unlink: the key line goes away there.
    lumy(d, "link", "edit", "box", "--compute", "--share", "--identity", str(d / "clientkey"))
    assert "(this device)" in lumy(d, "link", "devices", "box").stdout
    lumy(d, "link", "rm", "box")
    assert "lumy-device:" not in (d / "authorized_keys").read_text()


def test_launch_folder_and_folder_selection(plain_box):
    """`folder:` decides where commands start; skipped folders neither go up nor get deleted there."""
    d, port = plain_box
    lumy(d, "remote", "add", "box", f"{_user()}@127.0.0.1", "--port", str(port), "--identity",
         str(d / "clientkey"), "--workdir", str(d / "w"), "--runtime", "host",
         "-o", f"UserKnownHostsFile={d}/known_hosts", "-o", "StrictHostKeyChecking=yes")
    proj = d / "proj"
    for f in ("app/sub/m.py", "src/a.py", "src/old.py", "data/big.bin", ".lumy/dev.yaml"):
        (proj / f).parent.mkdir(parents=True, exist_ok=True)
        (proj / f).write_text("x\n")
    (proj / ".lumy" / "dev.yaml").write_text("folder: app\n")
    subprocess.run(["git", "init", "-q"], cwd=proj, check=True)

    assert lumy(proj, "folders", "--skip", "data").stdout.count("[ ] data") == 1
    ws = d / "w" / "work"
    out = lumy(proj, "run", "--", "pwd").stdout.strip()
    assert out.endswith("/app")                                   # launched in the folder
    remote = Path(out).parent
    assert remote.parent == ws and not (remote / "data").exists() and (remote / "src" / "a.py").exists()
    assert lumy(proj / "app" / "sub", "run", "--", "pwd").stdout.strip() == str(remote / "app" / "sub")
    assert lumy(proj / "src", "run", "--", "pwd").stdout.strip() == str(remote / "app")

    (remote / "data").mkdir()
    (remote / "data" / "results.bin").write_text("made remotely\n")
    (proj / "src" / "old.py").unlink()
    lumy(proj, "run", "--delete", "--", "true")
    assert not (remote / "src" / "old.py").exists()                # gone here -> gone there
    assert (remote / "data" / "results.bin").exists()             # skipped folder untouched

    lumy(proj, "folders", "--all")
    lumy(proj, "run", "--", "true")
    assert (remote / "data" / "big.bin").exists()


def _get(url: str) -> int:
    import urllib.error
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def _check_code(proj, expect_folder: str) -> None:
    import urllib.parse
    p = lumy(proj, "code", "--accept-license", "--no-open")
    link = p.stdout.strip().splitlines()[-1]
    u = urllib.parse.urlparse(link)
    assert u.hostname == "127.0.0.1" and urllib.parse.parse_qs(u.query)["tkn"]
    assert f"in {expect_folder}" in p.stderr
    assert _get(f"http://127.0.0.1:{u.port}/") == 403                 # no token, no VS Code
    assert _get(f"http://127.0.0.1:{u.port}/?tkn=wrong-token-123456") == 403
    assert _get(link) in (200, 202)                                    # 202: fetching the server
    again = lumy(proj, "code", "--accept-license", "--no-open")
    assert "already running" in again.stderr and again.stdout.strip().splitlines()[-1] == link
    lumy(proj, "code", "--stop")
    import socket
    with socket.socket() as s:                                         # tunnel closed
        assert s.connect_ex(("127.0.0.1", u.port)) != 0


def test_vscode_in_container(box):
    d, port, state = box
    lumy(d, "remote", "add", "box", f"{_user()}@127.0.0.1", "--port", str(port), "--identity",
         str(d / "clientkey"), "--workdir", str(d / "remote"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "-o", "StrictHostKeyChecking=yes")
    proj = d / "vsproj"
    (proj / ".devcontainer").mkdir(parents=True)
    (proj / "api").mkdir()
    (proj / "api" / "main.py").write_text("print('hi')\n")
    (proj / ".devcontainer" / "devcontainer.json").write_text(json.dumps(
        {"image": "python:3.12-slim", "workspaceFolder": "/workspaces/${localWorkspaceFolderBasename}/api"}))
    subprocess.run(["git", "init", "-q"], cwd=proj, check=True)
    state["projects"].append(proj)
    _check_code(proj, "api")
    ws = next((d / "remote" / "work").iterdir())
    assert (ws / ".lumy" / "vscode" / "bin" / "code").is_file()
    tok = (ws / ".lumy" / "vscode" / "data" / "token")
    assert oct(tok.stat().st_mode & 0o777) == "0o600"


def test_vscode_host_mode(box):
    d, port, _state = box
    lumy(d, "remote", "add", "box", f"{_user()}@127.0.0.1", "--port", str(port), "--identity",
         str(d / "clientkey"), "--workdir", str(d / "w"), "--runtime", "host",
         "-o", f"UserKnownHostsFile={d}/known_hosts", "-o", "StrictHostKeyChecking=yes")
    proj = d / "hproj"
    proj.mkdir()
    (proj / "notes.txt").write_text("x\n")
    (proj / ".lumy").mkdir()
    (proj / ".lumy" / "dev.yaml").write_text("spec: none\n")
    _check_code(proj, "the project root")


def test_pair_device_approved_by_another(plain_box):
    """A device with no login of its own gets in only when a linked device approves it."""
    d, port = plain_box
    ak = d / "authorized_keys"
    lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "box", "--port", str(port), "--yes",
         "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "--authorized-keys", str(ak), "--runtime", "host", "--workdir", str(d / "w"))
    other = {"LUMY_REMOTES": str(d / "cfg-b" / "remotes.yaml"), "XDG_CACHE_HOME": str(d / "c-b")}
    proj = d / "proj"
    proj.mkdir()

    req = lumy(d, "link", "request", "lab", env=other)
    code = req.stdout.strip()
    fp = re.search(r"SHA256:[A-Za-z0-9+/]+", req.stderr).group(0)
    assert code.startswith("lumy-pair-1:")

    appr = lumy(d, "link", "approve", code, "--yes", "--no-share", "-r", "box")
    assert fp in appr.stderr
    reply = appr.stdout.strip()
    assert lumy(d, "link", "accept", reply, check=False).returncode == 1          # not for this device
    lumy(d, "link", "accept", reply, env=other)
    assert lumy(proj, "run", "-r", "lab", "--", "echo", "from-b", env=other).stdout.strip() == "from-b"
    cfg_b = (d / "cfg-b" / "remotes.yaml").read_text()
    assert "StrictHostKeyChecking=yes" in cfg_b and "clientkey" not in cfg_b
    assert lumy(d, "link", "accept", reply, check=False, env=other).returncode == 1  # used up

    devices = lumy(d, "link", "devices", "box").stdout.splitlines()
    b = next(line for line in devices if "(this device)" not in line)
    assert "share=off" in b
    assert "already has open" in lumy(d, "link", "revoke", "box", b.split()[0]).stderr
    subprocess.run(["ssh", "-O", "exit", "-o", f"ControlPath={d}/c-b/lumy/ssh/%C", "-p", str(port),
                    f"{_user()}@127.0.0.1"], capture_output=True, check=False)     # its open session ends
    p = lumy(proj, "run", "-r", "lab", "--", "true", check=False, env=other)
    assert p.returncode != 0 and "Permission denied" in p.stderr
    assert ak.read_text().count("lumy-device:") == 1


def _hop_sshd(authorize: Path, known_hosts: Path, shared_ak: Path | None = None) -> tuple[Path, int]:
    """Another key-only sshd on 127.0.0.1 accepting `authorize`; its host key appended to known_hosts.
    With shared_ak it reads that authorized_keys instead (one home on several machines)."""
    d = Path(subprocess.check_output(["mktemp", "-d", "/tmp/lumy-e2e.XXXX"], text=True).strip())
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / "hostkey")], check=True)
    ak = shared_ak or d / "authorized_keys"
    if not shared_ak:
        shutil.copy(authorize, ak)
    port = _free_port()
    (d / "sshd_config").write_text(f"""Port {port}
ListenAddress 127.0.0.1
HostKey {d}/hostkey
AuthorizedKeysFile {ak}
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password
UsePAM no
StrictModes no
PidFile {d}/sshd.pid
""")
    subprocess.run([SSHD, "-f", str(d / "sshd_config"), "-E", str(d / "sshd.log")], check=True)
    with known_hosts.open("a") as f:
        f.write(f"[127.0.0.1]:{port} {' '.join((d / 'hostkey.pub').read_text().split()[:2])}\n")
    time.sleep(0.3)
    return d, port


def test_via_two_hops_and_pairing_through_them(plain_box):
    """device -> b1 -> b2 -> target, each hop with its own device key, pinned host key and permissions."""
    d, p1 = plain_box
    kh = d / "known_hosts"
    d2, p2 = _hop_sshd(d / "clientkey.pub", kh)
    d3, p3 = _hop_sshd(d / "clientkey.pub", kh)
    common = ["--yes", "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={kh}", "--runtime", "host"]
    try:
        lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "b1", "--port", str(p1), *common,
             "--authorized-keys", str(d / "authorized_keys"), "--workdir", str(d / "w1"))
        lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "b2", "--port", str(p2), "--via", "b1", *common,
             "--authorized-keys", str(d2 / "authorized_keys"), "--workdir", str(d / "w2"))
        assert f'permitopen="127.0.0.1:{p2}"' in (d / "authorized_keys").read_text()
        lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "tgt", "--port", str(p3), "--via", "b2", *common,
             "--authorized-keys", str(d3 / "authorized_keys"), "--workdir", str(d / "w3"))
        assert f'permitopen="127.0.0.1:{p3}"' in (d2 / "authorized_keys").read_text()
        assert "via b2" in lumy(d, "remote", "ls").stdout

        proj = d / "proj"
        proj.mkdir()
        (proj / "f.txt").write_text("synced through two hops\n")
        assert lumy(proj, "run", "-r", "tgt", "--", "cat", "f.txt").stdout == "synced through two hops\n"
        assert (d / "w3" / "work").is_dir() and not (d / "w1" / "work").exists()

        # A second device, paired hop by hop, with no login of its own anywhere.
        other = {"LUMY_REMOTES": str(d / "cfg-b" / "remotes.yaml"), "XDG_CACHE_HOME": str(d / "c-b")}
        for name, via in (("b1", None), ("b2", "b1"), ("tgt", "b2")):
            code = lumy(d, "link", "request", name, env=other).stdout.strip()
            reply = lumy(d, "link", "approve", code, "--yes").stdout.strip()
            lumy(d, "link", "accept", reply, env=other)
        assert lumy(proj, "run", "-r", "tgt", "--", "echo", "b-deep", env=other).stdout.strip() == "b-deep"
        assert (d2 / "authorized_keys").read_text().count(f'permitopen="127.0.0.1:{p3}"') == 2

        # Really through the hops: with b1 down a fresh connection to tgt fails.
        subprocess.run(["kill", (d / "sshd.pid").read_text().strip()], check=False)
        time.sleep(0.5)
        fresh = {"XDG_CACHE_HOME": str(d / "c-fresh")}
        assert lumy(proj, "run", "-r", "tgt", "--no-sync", "--", "true", check=False, env=fresh).returncode != 0
    finally:
        _stop_sshd(d2)
        _stop_sshd(d3)


def test_link_add_falls_back_to_pairing_when_it_cant_log_in(plain_box):
    """No approval when the new device can log in; when it can't, link add itself asks for one."""
    d, port = plain_box
    other = {"LUMY_REMOTES": str(d / "cfg-b" / "remotes.yaml"), "XDG_CACHE_HOME": str(d / "c-b")}
    opts = ["--port", str(port), "--yes", "-o", f"UserKnownHostsFile={d}/known_hosts",
            "--authorized-keys", str(d / "authorized_keys")]
    p = lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "nopw", *opts, "-o", "IdentityFile=/dev/null",
             env=other)
    assert "doesn't accept passwords, only: publickey" in p.stderr and "can't log in there by itself" in p.stderr
    code = p.stdout.strip()
    assert code.startswith("lumy-pair-1:")
    assert lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "nopw2", *opts, "-o", "IdentityFile=/dev/null",
                "--no-pairing", env=other, check=False).returncode == 1

    lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "box", *opts, "--identity", str(d / "clientkey"),
         "--runtime", "host", "--workdir", str(d / "w"))
    reply = lumy(d, "link", "approve", code, "--yes").stdout.strip()       # only one machine linked: no -r
    lumy(d, "link", "accept", reply, env=other)
    proj = d / "proj"
    proj.mkdir()
    assert lumy(proj, "run", "-r", "nopw", "--", "echo", "paired", env=other).stdout.strip() == "paired"


def test_via_with_one_home_on_both_machines(plain_box):
    """Like a university pool: the login node and the inner machine share ~/.ssh/authorized_keys."""
    d, p1 = plain_box
    kh, ak = d / "known_hosts", d / "authorized_keys"
    d2, p2 = _hop_sshd(d / "clientkey.pub", kh, shared_ak=ak)
    common = ["--yes", "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={kh}", "--runtime", "host",
              "--authorized-keys", str(ak)]
    try:
        lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "login", "--port", str(p1), *common,
             "-o", "ProxyJump=none", "--workdir", str(d / "w1"))
        lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "inner", "--port", str(p2), "--via", "login",
             *common, "--workdir", str(d / "w2"))
        lines = [x for x in ak.read_text().splitlines() if "lumy-device:" in x]
        assert len(lines) == 2 and sum(f'permitopen="127.0.0.1:{p2}"' in x for x in lines) == 1
        assert lumy(d, "run", "-r", "inner", "--no-sync", "--", "echo", "inner-ok").stdout.strip() == "inner-ok"

        lumy(d, "link", "rm", "inner")
        lines = [x for x in ak.read_text().splitlines() if "lumy-device:" in x]
        assert len(lines) == 1 and f"127.0.0.1:{p2}" not in lines[0]
        assert lumy(d, "run", "-r", "login", "--no-sync", "--", "echo", "login-ok").stdout.strip() == "login-ok"
    finally:
        _stop_sshd(d2)


def test_via_user_at_host_sets_up_a_pass_through(plain_box):
    """One command for login node + inner machine; only the inner one is a machine you use."""
    d, p1 = plain_box
    kh, ak = d / "known_hosts", d / "authorized_keys"
    d2, p2 = _hop_sshd(d / "clientkey.pub", kh, shared_ak=ak)
    try:
        lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "inner", "--port", str(p2),
             "--via", f"{_user()}@127.0.0.1:{p1}", "--yes", "--identity", str(d / "clientkey"),
             "-o", f"UserKnownHostsFile={kh}", "-o", "ProxyJump=none", "--runtime", "host",
             "--authorized-keys", str(ak), "--via-authorized-keys", str(ak), "--workdir", str(d / "w2"))
        lines = [x for x in ak.read_text().splitlines() if "lumy-device:" in x]
        hop = next(x for x in lines if f'permitopen="127.0.0.1:{p2}"' in x)
        assert len(lines) == 2 and 'command="' in hop and "pty" not in hop.split(" ssh-")[0]
        assert "pass-through for inner" in lumy(d, "link", "ls").stdout
        assert lumy(d, "run", "-r", "inner", "--no-sync", "--", "echo", "inner-ok").stdout.strip() == "inner-ok"
        assert "default: inner" in lumy(d, "remote", "ls").stdout or "* inner" in lumy(d, "link", "ls").stdout

        lumy(d, "link", "rm", "inner")
        assert "lumy-device:" not in ak.read_text()
        assert "no linked machines" in lumy(d, "link", "ls").stdout
    finally:
        _stop_sshd(d2)


def test_pass_through_with_its_own_authorized_keys(plain_box):
    d, p1 = plain_box
    kh = d / "known_hosts"
    d2, p2 = _hop_sshd(d / "clientkey.pub", kh)
    try:
        lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "inner", "--port", str(p2),
             "--via", f"{_user()}@127.0.0.1:{p1}", "--yes", "--identity", str(d / "clientkey"),
             "-o", f"UserKnownHostsFile={kh}", "--runtime", "host", "--workdir", str(d / "w2"),
             "--authorized-keys", str(d2 / "authorized_keys"), "--via-authorized-keys", str(d / "authorized_keys"))
        lumy(d, "link", "edit", "inner", "--no-share", "--yes")          # hop untouched by the target's edits
        assert f'permitopen="127.0.0.1:{p2}"' in (d / "authorized_keys").read_text()
        lumy(d, "link", "rm", "inner", "--identity", str(d / "clientkey"))
        assert "lumy-device:" not in (d / "authorized_keys").read_text()
        assert "lumy-device:" not in (d2 / "authorized_keys").read_text()
    finally:
        _stop_sshd(d2)


def test_project_by_path_instead_of_cd(plain_box):
    d, port = plain_box
    lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "box", "--port", str(port), "--yes",
         "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "--authorized-keys", str(d / "authorized_keys"), "--runtime", "host", "--workdir", str(d / "w"))
    proj = d / "proj"
    (proj / "sub").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(proj)], check=True)
    (proj / "sub" / "f.txt").write_text("from sub\n")
    assert lumy(d, "run", "-C", str(proj / "sub"), "--", "cat", "f.txt").stdout == "from sub\n"
    assert lumy(d, "-C", str(proj), "run", "--", "cat", "sub/f.txt").stdout == "from sub\n"
    err = lumy(d, "up", str(proj / "sub"), "--no-shell").stderr
    assert "syncing proj to box ..." in err and "preparing the environment on box ..." in err
    assert [p.parent.name for p in (d / "w" / "work").glob("*/sub/f.txt")] == ["sub"]
    assert "not a folder" in lumy(d, "up", str(proj / "nope"), check=False).stderr


def test_folder_on_the_remote_and_remote_path(plain_box):
    """box:/path opens a folder that lives there (no sync); --remote-path places a local project's copy."""
    d, port = plain_box
    lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "box", "--port", str(port), "--yes",
         "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "--authorized-keys", str(d / "authorized_keys"), "--runtime", "host", "--workdir", str(d / "w"))
    there = d / "on-remote" / "thesis"
    (there / ".lumy").mkdir(parents=True)
    (there / "data.txt").write_text("remote data\n")
    (there / ".lumy" / "dev.yaml").write_text("env: {FROM_REMOTE_CONFIG: 'yes'}\n")
    here = d / "here"
    here.mkdir()
    assert lumy(here, "run", "-C", f"box:{there}", "--", "cat", "data.txt").stdout == "remote data\n"
    assert lumy(here, "-C", f":{there}", "run", "--", "sh", "-c", "echo $FROM_REMOTE_CONFIG").stdout == "yes\n"
    lumy(here, "run", "-C", f"box:{there}", "--pull", "out.txt", "--", "sh", "-c", "echo made > out.txt")
    assert (here / "out.txt").read_text() == "made\n" and not (d / "w" / "work").exists()
    assert "not a folder there" in lumy(here, "run", "-C", f"box:{d}/nope", "--", "true", check=False).stderr
    assert "works with" in lumy(here, "pull", "-C", f"box:{there}", "x", check=False).stderr

    proj = d / "proj"
    proj.mkdir()
    subprocess.run(["git", "init", "-q", str(proj)], check=True)
    (proj / "f.txt").write_text("placed\n")
    assert lumy(proj, "run", "--remote-path", str(d / "placed"), "--", "pwd").stdout.strip() == str(d / "placed")
    assert (d / "placed" / "f.txt").read_text() == "placed\n"
    (proj / ".lumy").mkdir()
    (proj / ".lumy" / "dev.yaml").write_text(f"remote_path: {d}/placed2\n")
    assert lumy(proj, "run", "--", "cat", "f.txt").stdout == "placed\n" and (d / "placed2" / "f.txt").is_file()
    assert not (d / "w" / "work").exists()


def test_sync_without_rsync_sends_changes_only_and_no_secrets(plain_box, tmp_path):
    d, port = plain_box
    norsync = tmp_path / "bin"
    norsync.mkdir()
    for b in Path("/usr/bin").iterdir():
        if b.name != "rsync":
            (norsync / b.name).symlink_to(b)
    env = {"PATH": f"{Path(sys.executable).parent}:{norsync}"}
    lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "box", "--port", str(port), "--yes",
         "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "--authorized-keys", str(d / "authorized_keys"), "--runtime", "host", "--workdir", str(d / "w"))
    home = d / "home"
    for f in ("notes.txt", "chem/run.py", ".cache/huge.bin", ".ssh/id_ed25519"):
        (home / f).parent.mkdir(parents=True, exist_ok=True)
        (home / f).write_text(f)
    out = lumy(home, "run", "--remote-path", str(d / "copy"), "--", "ls", "-A", env=env)
    assert "no rsync here: tar" in out.stderr and "sending 2 changed file(s)" in out.stderr
    assert sorted(out.stdout.split()) == [".lumy", "chem", "notes.txt"]
    again = lumy(home, "run", "--remote-path", str(d / "copy"), "--", "true", env=env)
    assert "sending" not in again.stderr
    (home / "notes.txt").write_text("edited")
    third = lumy(home, "run", "--remote-path", str(d / "copy"), "--", "cat", "notes.txt", env=env)
    assert "sending 1 changed file(s)" in third.stderr and third.stdout == "edited"


def test_remote_workdir_moves_lumys_copies(plain_box):
    d, port = plain_box
    lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "box", "--port", str(port), "--yes",
         "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "--authorized-keys", str(d / "authorized_keys"), "--runtime", "host", "--workdir", str(d / "w"))
    assert lumy(d, "remote", "workdir", "box").stdout.strip() == f"box: workdir={d}/w"
    lumy(d, "remote", "workdir", "box", str(d / "local-disk"))
    proj = d / "proj"
    proj.mkdir()
    (proj / "f.txt").write_text("moved\n")
    assert lumy(proj, "run", "--", "cat", "f.txt").stdout == "moved\n"
    assert list((d / "local-disk" / "work").glob("*/f.txt")) and not (d / "w" / "work").exists()


def test_link_add_workdir_local_means_that_machines_local_disk(plain_box):
    d, port = plain_box
    lumy(d, "link", "add", f"{_user()}@127.0.0.1", "--name", "box", "--port", str(port), "--yes",
         "--identity", str(d / "clientkey"), "-o", f"UserKnownHostsFile={d}/known_hosts",
         "--authorized-keys", str(d / "authorized_keys"), "--runtime", "host", "--workdir", "local")
    assert lumy(d, "remote", "workdir", "box").stdout.strip() == f"box: workdir=/var/tmp/lumy-{os.getuid()}"
