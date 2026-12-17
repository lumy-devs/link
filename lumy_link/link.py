"""Link this device to a machine: one SSH login, then a key that only this device has.

`lumy link add me@host` logs in once the way you normally do (password, agent,
existing key, 2FA), then:

1. makes a key for this device in ~/.config/lumy/keys (0600; or a FIDO key with
   `--key-type ed25519-sk`, which can't be copied off the security key),
2. installs its public half in the remote's authorized_keys with the options
   below, so the *server* enforces what this device may do,
3. pins the host key the login just verified (HostKeyAlias + its own known_hosts),
4. stores the remote with that key only (IdentitiesOnly), and checks it works.

After that, every `lumy` command reconnects over the same link without asking.

What a linked device may do, per device, chosen with checkboxes (all on by default):

    always   -L tunnels to the remote's own loopback (127.0.0.1 / localhost) only
    compute  commands, shells, containers (lumy up / run / shell ...)
    share    -R tunnels: publish this device's ports on the remote's loopback

Encoded as authorized_keys options (OpenSSH >= 7.8 for permitlisten):

    restrict,port-forwarding,permitopen="127.0.0.1:*",permitopen="localhost:*"
      compute on : ,pty                      compute off: ,command="<refusal>"
      share on   : ,permitlisten="127.0.0.1:*",permitlisten="localhost:*"
      share off  : ,permitlisten="lumy-sharing-off:1"   (valid, never matches)

Note: with compute on the device has a shell as that user, so it could edit
its own line; the restrictions protect you from a device you *don't* give
compute to. Each line carries `lumy-device:<id>:<name>`, so `lumy link devices`
lists them and `lumy link revoke` removes one from any device with access.

Pairing without a login of its own: `lumy link request` on the new device
prints a code (its key, id, a nonce); `lumy link approve CODE` on a linked
device installs it and prints a reply (address + the host keys that device
pinned); `lumy link accept REPLY` pins those and stores the remote. The codes
are only as trustworthy as the way you carry them, hence the fingerprint check.
"""
from __future__ import annotations

import base64
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import time
import zlib
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import yaml

from .remotes import _HOST, _HOSTPORT, _NAME, Remote, RemoteError, store_path
from .transport import SshTransport, TransportError, config_problem, unshared

PERMS = (
    ("compute", "Compute: run code, shells and containers there (lumy up / run)"),
    ("share", "Device sharing: publish this device's ports there (reverse tunnels)"),
)
REFUSAL = "echo 'lumy: compute is off for this device (lumy link edit)' >&2; exit 1"
_ID = re.compile(r"^[0-9a-f]{16}$")
_KEYLINE = re.compile(r"^(?P<opts>.*?)\s*(?P<type>(?:sk-)?(?:ssh-ed25519|ecdsa-sha2-\S+|ssh-rsa)(?:@openssh\.com)?)"
                      r"\s+(?P<b64>[A-Za-z0-9+/=]+)\s+lumy-device:(?P<id>[0-9a-f]{16}):(?P<name>\S*)\s*$")
_PIN_OPTS = ("hostkeyalias", "userknownhostsfile", "stricthostkeychecking")
_DEVNAME = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
_DEVICE_PUB = re.compile(r"^(?:ssh-ed25519|sk-ssh-ed25519@openssh\.com) [A-Za-z0-9+/]{20,400}={0,3}$")
_HOST_PUB = re.compile(r"^(?:ssh-ed25519|ecdsa-sha2-nistp(?:256|384|521)|ssh-rsa|"
                       r"sk-ssh-ed25519@openssh\.com|sk-ecdsa-sha2-nistp256@openssh\.com) [A-Za-z0-9+/]{20,2000}={0,3}$")
_NONCE = re.compile(r"^[0-9a-f]{32}$")
REQUEST_PREFIX = "lumy-pair-1:"
REPLY_PREFIX = "lumy-paired-1:"
PAIRING_TTL = 24 * 3600


class LinkError(RemoteError):
    pass


def config_dir() -> Path:
    return store_path().parent


def device() -> dict:
    """This device's stable identity: a random id + a readable name."""
    f = config_dir() / "device.yaml"
    if f.is_file():
        d = yaml.safe_load(f.read_text()) or {}
        if _ID.match(str(d.get("id", ""))):
            return d
    name = re.sub(r"[^A-Za-z0-9._-]", "-", socket.gethostname()).strip("-")[:40] or "device"
    d = {"id": secrets.token_hex(8), "name": name}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(yaml.safe_dump(d))
    return d


def key_options(compute: bool, share: bool, jump_to=()) -> str:
    o = ['restrict', 'port-forwarding', 'permitopen="127.0.0.1:*"', 'permitopen="localhost:*"']
    o += [f'permitopen="{hp}"' for hp in sorted(set(jump_to))]
    o += ['pty'] if compute else [f'command="{REFUSAL}"']
    o += (['permitlisten="127.0.0.1:*"', 'permitlisten="localhost:*"'] if share
          else ['permitlisten="lumy-sharing-off:1"'])
    return ",".join(o)


def key_path(remote_name: str) -> Path:
    return config_dir() / "keys" / f"{remote_name}_{device()['id']}"


def ensure_key(remote_name: str, key_type: str = "ed25519", passphrase: bool = False) -> str:
    """Create this device's key for the remote if needed; return 'type base64'."""
    if key_type not in ("ed25519", "ed25519-sk"):
        raise LinkError("key type must be ed25519 or ed25519-sk")
    p = key_path(remote_name)
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(p.parent, 0o700)
    if not p.exists():
        dev = device()
        argv = ["ssh-keygen", "-q", "-t", key_type, "-f", str(p), "-C", f"lumy-device:{dev['id']}:{dev['name']}"]
        if not passphrase:
            argv += ["-N", ""]
        if subprocess.run(argv, check=False).returncode != 0:
            raise LinkError("ssh-keygen failed")
    os.chmod(p, 0o600)
    typ, b64 = Path(f"{p}.pub").read_text().split()[:2]
    return f"{typ} {b64}"


def authorized_line(pub: str, compute: bool, share: bool, dev: dict | None = None, jump_to=()) -> str:
    dev = dev or device()
    if not (_ID.match(dev["id"]) and _DEVNAME.match(dev["name"])):
        raise LinkError("bad device id or name")
    if not all(_HOSTPORT.match(hp) for hp in jump_to):
        raise LinkError("bad jump target")
    return f"{key_options(compute, share, jump_to)} {pub} lumy-device:{dev['id']}:{dev['name']}"


def _key_b64(line: str) -> str:
    m = re.search(r"(?:^|\s)(?:sk-)?(?:ssh-ed25519|ecdsa-sha2-\S+|ssh-rsa)(?:@openssh\.com)? ([A-Za-z0-9+/]+={0,3})(?:\s|$)",
                  line)
    if not m:
        raise LinkError("bad key line")
    return m.group(1)


def remote_script(mode: str, device_id: str, line: str | None = None, ak: str | None = None,
                  key: str | None = None) -> str:
    """add / remove a line of this device, or list all lumy device lines.

    Lines are replaced per key, not per device: one home directory (and so one
    authorized_keys) is often shared by several machines, each linked with its
    own key. remove without a key drops every line of the device (revoke)."""
    if not _ID.match(device_id):
        raise LinkError(f"bad device id {device_id!r}")
    if mode == "add":
        if not line or "\n" in line:
            raise LinkError("bad key line")
        key = _key_b64(line)
    if key is not None and not re.fullmatch(r"[A-Za-z0-9+/]+={0,3}", key):
        raise LinkError("bad key")
    akx = shlex.quote(ak) if ak else '"$HOME"/.ssh/authorized_keys'
    s = ["set -e", "umask 077", f"AK={akx}", 'D=$(dirname "$AK"); [ -d "$D" ] || mkdir -p "$D"',
         '[ -f "$AK" ] || : > "$AK"']
    if mode == "list":
        s.append("grep -F 'lumy-device:' \"$AK\" | sed 's/^/LUMY_KEY /' || true")
    elif mode in ("add", "remove"):
        tag = shlex.quote("lumy-device:" + device_id + ":")
        if key is None:
            drop = f"grep -v -F {tag} \"$AK\" > \"$tmp\" || true"
        else:
            drop = (f"awk -v t={tag} -v k={shlex.quote(' ' + key + ' ')} "
                    "'index($0, t) && index($0 \" \", k) {next} {print}' \"$AK\" > \"$tmp\"")
        s += ['tmp="$AK.lumy.$$"', drop]
        if mode == "add":
            s.append(f'printf "%s\\n" {shlex.quote(line)} >> "$tmp"')
        # Rewrite in place: keeps the file's owner, mode and SELinux label.
        s += ['cat "$tmp" > "$AK"', 'rm -f "$tmp"', "echo LUMY_OK"]
    else:
        raise LinkError(mode)
    return "\n".join(s) + "\n"


def parse_list(out: str) -> list[dict]:
    rows = []
    for raw in out.splitlines():
        if not raw.startswith("LUMY_KEY "):
            continue
        m = _KEYLINE.match(raw[len("LUMY_KEY "):])
        if not m:
            continue
        opts = m.group("opts")
        jump_to = [hp for hp in re.findall(r'permitopen="([^"]+)"', opts)
                   if hp not in ("127.0.0.1:*", "localhost:*")]
        rows.append({"id": m.group("id"), "name": m.group("name"), "type": m.group("type"),
                     "jump_to": jump_to,
                     "compute": "command=" not in opts and "pty" in opts,
                     "share": 'permitlisten="127.0.0.1:*"' in opts,
                     "restricted": opts.startswith("restrict"),
                     "key": f"{m.group('type')} {m.group('b64')}"})
    return rows


# --------------------------------------------------------------- host keys

def _ssh_g(remote: Remote) -> dict[str, str]:
    t = SshTransport(remote)
    argv = ["ssh", "-G", *t.ssh_opts(), "--", remote.host]
    out = subprocess.run(argv, capture_output=True, text=True, check=False).stdout
    cfg: dict[str, str] = {}
    for line in out.splitlines():
        k, _, v = line.partition(" ")
        cfg.setdefault(k.lower(), v)
    return cfg


def pin_file(name: str) -> Path:
    return config_dir() / "known_hosts" / name


def known_host_keys(bootstrap: Remote) -> list[str]:
    """'type base64' of every host key ssh trusts for this remote, as configured."""
    cfg = _ssh_g(bootstrap)
    host = cfg.get("hostkeyalias") or cfg.get("hostname") or bootstrap.host.rpartition("@")[2]
    port = cfg.get("port", "22")
    # A HostKeyAlias replaces host *and* port in known_hosts.
    lookup = host if port == "22" or cfg.get("hostkeyalias") else f"[{host}]:{port}"
    files = (cfg.get("userknownhostsfile", "") + " " + cfg.get("globalknownhostsfile", "")).split()
    lines = []
    for f in files:
        f = os.path.expanduser(f)
        if not os.path.isfile(f):
            continue
        out = subprocess.run(["ssh-keygen", "-F", lookup, "-f", f], capture_output=True, text=True,
                             check=False).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and not line.startswith(("#", "@")):
                lines.append(f"{parts[1]} {parts[2]}")
    return list(dict.fromkeys(lines))


def write_pins(alias: str, dest: Path, keys: list[str]) -> None:
    lines = [f"{alias} {k}" for k in keys]
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    existing = dest.read_text().splitlines() if dest.exists() else []
    merged = list(dict.fromkeys(existing + lines))
    dest.write_text("\n".join(merged) + ("\n" if merged else ""))
    os.chmod(dest, 0o600)


def seed_pins(bootstrap: Remote, alias: str, dest: Path) -> int:
    """Copy host keys ssh already trusts for this host into dest, under `alias`."""
    keys = known_host_keys(bootstrap)
    write_pins(alias, dest, keys)
    return len(keys)


def _strip_pins(opts: list[str]) -> list[str]:
    return [o for o in opts if o.split("=", 1)[0].lower() not in _PIN_OPTS]


def pinned_options(name: str, extra: list[str], strict: str) -> list[str]:
    pf = pin_file(name)
    if re.search(r"\s", str(pf)):
        raise LinkError(f"{pf}: lumy's config path has whitespace; set LUMY_REMOTES to a path without")
    return [f"HostKeyAlias=lumy-{name}", f"UserKnownHostsFile={pf}", f"StrictHostKeyChecking={strict}",
            *_strip_pins(extra)]


# --------------------------------------------------------------- transports

class OwnConnection(SshTransport):
    """No ControlMaster: a session authenticated one way (password, another key)
    must never be reused by a connection that should be limited to the device key."""

    def ssh_opts(self):
        return unshared(super().ssh_opts())


def close_master(remote: Remote) -> None:
    """End a shared connection made with other credentials (it would bypass the key's limits)."""
    if remote.is_local:
        return
    opts = SshTransport(remote).ssh_opts()
    subprocess.run(["ssh", *opts, "-O", "exit", "--", remote.host], capture_output=True, check=False)


def bootstrap_remote(r: Remote, identity: str | None = None) -> Remote:
    """The same machine, logged into with the user's normal credentials, host key pinned."""
    return replace(r, identity=identity, ssh_options=pinned_options(r.name, r.ssh_options, "ask"))


def auth_methods(r: Remote, identity: str | None = None) -> list[str] | None:
    """What the server offers before any login attempt, e.g. ['publickey', 'password']."""
    t = OwnConnection(bootstrap_remote(r, identity))
    argv = ["ssh", *t.ssh_opts(), "-o", "BatchMode=yes", "-o", "PreferredAuthentications=none",
            "-T", "--", r.host, "true"]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=20,
                           check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"Permission denied \(([^)]*)\)", p.stderr)
    return m.group(1).split(",") if m else None


def run_bootstrap(r: Remote, script: str, identity: str | None = None) -> str:
    t = OwnConnection(bootstrap_remote(r, identity))
    p = t.run(script, check=False, stdout_only=True)
    if p.returncode != 0:
        msg = f"could not log in to {r.host} to change its keys (exit {p.returncode})"
        cfg = config_problem(t.ssh_opts(), r.host)
        if cfg:
            raise TransportError(f"{msg}: {cfg}")
        methods = auth_methods(r, identity)
        if methods is not None and not {"password", "keyboard-interactive"} & set(methods):
            msg += (f". It doesn't accept passwords, only: {', '.join(methods)}. Log in once with a key it "
                    f"already trusts (--identity ~/.ssh/KEY), or have a linked device approve this one "
                    f"(lumy link request {r.name})")
        raise TransportError(msg)
    return p.stdout.decode(errors="replace")


def run_as_device(r: Remote, script: str) -> subprocess.CompletedProcess:
    t = OwnConnection(replace(r, ssh_options=[*r.ssh_options, "BatchMode=yes"]))
    return t.run(script, check=False, capture=True)


def verify(r: Remote) -> str:
    """'compute', 'tunnel-only' or raises: proves the device key + pinned host key work."""
    p = run_as_device(r, "echo LUMY_LINK_OK")
    out = p.stdout.decode(errors="replace") + p.stderr.decode(errors="replace")
    if p.returncode == 0 and "LUMY_LINK_OK" in out:
        return "compute"
    if "compute is off for this device" in out:
        return "tunnel-only"
    raise LinkError(f"the device key does not work on {r.host}: {out.strip()[-500:]}")


def change_keys(r: Remote, script: str, identity: str | None) -> str:
    """Run a key-changing script: over the device link if it has compute, else a normal login."""
    if r.link and r.link.get("compute"):
        p = run_as_device(r, script)
        if p.returncode == 0:
            return p.stdout.decode(errors="replace")
    return run_bootstrap(r, script, identity)


def link_record(device_id: str, compute: bool, share: bool, key_type: str, ak: str | None,
                jump_to=None) -> dict:
    rec = {"device": device_id, "compute": compute, "share": share, "key_type": key_type,
           "authorized_keys": ak, "linked": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if jump_to:
        rec["jump_to"] = sorted(set(jump_to))
    return rec


def target_of(r: Remote) -> str:
    """host:port the hop in front of r must let this device open (ssh -W %h:%p)."""
    cfg = _ssh_g(r)
    host, port = cfg.get("hostname") or r.host.rpartition("@")[2], cfg.get("port", "22")
    hp = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    if not _HOSTPORT.match(hp):
        raise LinkError(f"can't work out where {r.name} is ({hp!r})")
    return hp


def allow_jump(via: Remote, hp: str, identity: str | None = None, add: bool = True) -> Remote:
    """Add/remove permitopen="hp" on this device's line on `via`; returns the updated record."""
    if not via.link:
        return via                       # your own ssh setup decides what that hop allows
    have = set(via.link.get("jump_to") or [])
    want = have | {hp} if add else have - {hp}
    if want == have:
        return via
    pub = ensure_key(via.name, via.link.get("key_type", "ed25519"))
    line = authorized_line(pub, via.link["compute"], via.link["share"], jump_to=sorted(want))
    out = change_keys(via, remote_script("add", via.link["device"], line, via.link.get("authorized_keys")),
                      identity)
    if "LUMY_OK" not in out:
        raise LinkError(f"{via.name} did not confirm the key change")
    close_master(via)
    link = {**via.link, "jump_to": sorted(want)}
    if not want:
        link.pop("jump_to")
    return replace(via, link=link).validate()


# ------------------------------------------------------------------ pairing

def _encode(prefix: str, obj: dict) -> str:
    raw = zlib.compress(json.dumps(obj, separators=(",", ":")).encode(), 9)
    return prefix + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode(prefix: str, code: str) -> dict:
    code = "".join(code.split())
    if not code.startswith(prefix):
        raise LinkError(f"not a {prefix.rstrip(':')} code")
    body = code[len(prefix):]
    try:
        raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        d = zlib.decompressobj()
        data = d.decompress(raw, 65536)
        if d.unconsumed_tail:
            raise ValueError("too long")
        obj = json.loads(data)
    except (ValueError, zlib.error) as e:
        raise LinkError(f"damaged code ({e}); copy it again in full") from None
    if not isinstance(obj, dict):
        raise LinkError("damaged code")
    return obj


def fingerprint(pub: str) -> str:
    p = subprocess.run(["ssh-keygen", "-lf", "-"], input=pub + "\n", capture_output=True, text=True, check=False)
    parts = p.stdout.split()
    if p.returncode != 0 or len(parts) < 2:
        raise LinkError("not a valid public key")
    return parts[1]


def _pending_dir() -> Path:
    return config_dir() / "pending"


def make_request(name: str, key_type: str = "ed25519", passphrase: bool = False) -> tuple[str, str]:
    """New device: key + pending record; returns (code, key fingerprint)."""
    if not _NAME.match(name) or name == "local":
        raise LinkError(f"bad name {name!r}: use a-z, 0-9, - and _")
    pub = ensure_key(name, key_type, passphrase)
    dev = device()
    nonce = secrets.token_hex(16)
    d = _pending_dir()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    f = d / f"{name}.yaml"
    f.write_text(yaml.safe_dump({"nonce": nonce, "key_type": key_type, "created": int(time.time())}))
    os.chmod(f, 0o600)
    code = _encode(REQUEST_PREFIX, {"id": dev["id"], "name": dev["name"], "pub": pub, "nonce": nonce,
                                    "for": name})
    return code, fingerprint(pub)


def parse_request(code: str) -> dict:
    r = _decode(REQUEST_PREFIX, code)
    ok = (isinstance(r.get("id"), str) and _ID.match(r["id"]) and isinstance(r.get("name"), str)
          and _DEVNAME.match(r["name"]) and isinstance(r.get("pub"), str) and _DEVICE_PUB.match(r["pub"])
          and isinstance(r.get("nonce"), str) and _NONCE.match(r["nonce"])
          and (r.get("for") is None or isinstance(r["for"], str) and _NAME.match(r["for"])))
    if not ok:
        raise LinkError("the pairing code is not valid")
    r["fingerprint"] = fingerprint(r["pub"])
    return r


def _address(r: Remote) -> tuple[str, int | None]:
    cfg = _ssh_g(r)
    port = int(cfg.get("port", "22"))
    return f"{cfg.get('user', '')}@{cfg.get('hostname', '')}", None if port == 22 else port


def make_reply(r: Remote, req: dict, compute: bool, share: bool, ak: str | None,
               via: Remote | None = None) -> str:
    """Approving device: what the new one needs to reach the same account."""
    cfg = _ssh_g(r)
    user, host = cfg.get("user", ""), cfg.get("hostname", "")
    keys = [k for k in known_host_keys(r) if _HOST_PUB.match(k)]
    keys = [k for k in keys if k.startswith("ssh-ed25519 ")] or keys
    if not (user and host and keys):
        raise LinkError(f"no pinned host key or address for {r.name} on this device")
    port = int(cfg.get("port", "22"))
    return _encode(REPLY_PREFIX, {
        "nonce": req["nonce"], "id": req["id"], "host": f"{user}@{host}", "port": None if port == 22 else port,
        "jump": r.jump, "kex": r.kex, "runtime": r.runtime, "gpus": r.gpus, "workdir": r.workdir, "ak": ak,
        "compute": compute, "share": share, "hostkeys": keys,
        "via": None if via is None else {"address": _address(via), "target": target_of(r)}})


def accept_reply(code: str) -> tuple[Remote, str]:
    """New device: check the reply answers our request, pin, store, verify."""
    rep = _decode(REPLY_PREFIX, code)
    if not (isinstance(rep.get("nonce"), str) and _NONCE.match(rep["nonce"])):
        raise LinkError("the reply is not valid")
    dev = device()
    if rep.get("id") != dev["id"]:
        raise LinkError("this reply is for another device")
    name = pend = None
    for f in sorted(_pending_dir().glob("*.yaml")) if _pending_dir().is_dir() else []:
        p = yaml.safe_load(f.read_text()) or {}
        if secrets.compare_digest(str(p.get("nonce", "")), rep["nonce"]):
            name, pend = f.stem, p
            break
    if not name:
        raise LinkError("no pairing request here matches this reply (lumy link request NAME first)")
    if time.time() - int(pend.get("created", 0)) > PAIRING_TTL:
        raise LinkError("that pairing request is over a day old; make a new one")
    keys = rep.get("hostkeys")
    if not (isinstance(keys, list) and keys and all(isinstance(k, str) and _HOST_PUB.match(k) for k in keys)):
        raise LinkError("the reply carries no valid host key")
    host = rep.get("host")
    if not (isinstance(host, str) and _HOST.match(host) and not host.startswith("-")):
        raise LinkError("the reply has a bad address")
    ak = rep.get("ak")
    if ak is not None and (not isinstance(ak, str) or "\n" in ak):
        raise LinkError("the reply has a bad authorized_keys path")
    if not all(isinstance(rep.get(k), bool) for k in ("compute", "share")):
        raise LinkError("the reply is not valid")
    via_name, hop = None, rep.get("via")
    if hop is not None:
        try:
            (vhost, vport), target = hop["address"], hop["target"]
        except (KeyError, TypeError, ValueError):
            raise LinkError("the reply is not valid") from None
        if not (isinstance(target, str) and _HOSTPORT.match(target)):
            raise LinkError("the reply has a bad jump target")
        from .remotes import Store
        st = Store.load()
        via_name = next((o.name for o in st.remotes.values()
                         if o.link and (o.host, o.port) == (vhost, vport)), None)
        if via_name is None:
            raise LinkError(f"this machine is reached through {vhost}, which isn't linked here: "
                            "pair with that one first")
        v = st.remotes[via_name]
        st.remotes[via_name] = replace(v, link={**v.link, "jump_to": sorted(
            set(v.link.get("jump_to") or []) | {target})}).validate()
        st.save()
    try:
        r = Remote(name=name, host=host, port=rep.get("port"), jump=rep.get("jump"),
                   runtime=rep.get("runtime", "auto"), gpus=rep.get("gpus", "auto"),
                   workdir=rep.get("workdir", ".lumy"), kex=rep.get("kex", "pq"), via=via_name,
                   identity=str(key_path(name)), ssh_options=pinned_options(name, [], "yes"),
                   link=link_record(dev["id"], rep["compute"], rep["share"],
                                    str(pend.get("key_type", "ed25519")), ak)).validate()
    except (TypeError, ValueError) as e:
        raise LinkError(f"the reply is not valid ({e})") from None
    pf = pin_file(name)
    pf.unlink(missing_ok=True)
    write_pins(f"lumy-{name}", pf, keys)
    mode = verify(r)
    (_pending_dir() / f"{name}.yaml").unlink(missing_ok=True)
    return r, mode
