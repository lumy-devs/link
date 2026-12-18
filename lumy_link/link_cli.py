"""`lumy link` and `lumy share`: pair this device with a machine, per-device permissions.

    lumy link add USER@HOST [--name N] [--port P] [--via REMOTE | --jump J] [--identity LOGIN_KEY] [-o K=V]
                  [--no-compute] [--no-share] [--yes] [--key-type ed25519|ed25519-sk] [--passphrase]
                  [--authorized-keys PATH] [--runtime R] [--gpus G] [--workdir W] [--default]
    lumy link ls
    lumy link edit NAME [--compute/--no-compute] [--share/--no-share] [--yes]
    lumy link devices NAME              every device linked to that account (this one marked)
    lumy link revoke NAME DEVICE_ID     unlink another device
    lumy link rm NAME [--local-only]    unlink this device (removes its key there and here)
    lumy link request NAME              new device: print a pairing code (no login needed)
    lumy link approve [CODE] [-r NAME]  linked device: let that device in, print a reply
    lumy link accept [REPLY]            new device: finish pairing
    lumy share PORT [--as REMOTE_PORT] [-r NAME] [--background]
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from pathlib import Path

from . import checklist, link, remotes, tunnel
from .remotes import Remote


def _say(msg: str) -> None:
    print(f"lumy: {msg}", file=sys.stderr, flush=True)


def _choose(title: str, current: dict, a) -> dict | None:
    """Checkboxes, all on by default; flags or --yes skip the question."""
    vals = {k: current.get(k, True) for k, _ in link.PERMS}
    for k, _ in link.PERMS:
        flag = getattr(a, k, None)
        if flag is not None:
            vals[k] = flag
    if a.yes or any(getattr(a, k, None) is not None for k, _ in link.PERMS):
        return vals
    res = checklist.checklist(title, [label for _, label in link.PERMS], [vals[k] for k, _ in link.PERMS])
    if res is None:
        return None
    return {k: v for (k, _), v in zip(link.PERMS, res, strict=True)}


def _describe(compute: bool, share: bool) -> str:
    return (f"tunnels to its loopback; compute {'on' if compute else 'off'}; "
            f"sharing {'on' if share else 'off'}")


def _is_address(via: str, st) -> bool:
    return via not in st.remotes and ("@" in via or "." in via)


def _add_hop(a, name: str, hp: str) -> str:
    """--via USER@HOST: link that host as a pass-through only (no compute, no sharing, jump to hp)."""
    hop = f"{name}-hop"
    m = re.fullmatch(r"([^\[\]]+):(\d+)", a.via)
    host, port = (m.group(1), int(m.group(2))) if m else (a.via, None)
    _say(f"setting up {host} as a pass-through to {hp} only (no compute there): remote {hop!r}")
    ns = argparse.Namespace(**{**vars(a), "host": host, "name": hop, "via": None, "jump": None, "port": port,
                               "compute": False, "share": False, "yes": True, "default": False,
                               "workdir": ".lumy", "hop_for": name, "jump_to": [hp],
                               "authorized_keys": a.via_authorized_keys})
    if cmd_link_add(ns) != 0:
        raise link.LinkError(f"could not set up {a.via}")
    return hop


def cmd_link_add(a) -> int:
    st = remotes.Store.load()
    name = a.name or a.host.rpartition("@")[2].split(".")[0].lower()
    if name == "local":
        raise link.LinkError("'local' is built in; pass --name")
    hop_for, jump_to = getattr(a, "hop_for", None), getattr(a, "jump_to", None) or ()
    if a.via and _is_address(a.via, st):
        direct = Remote(name=name, host=a.host, port=a.port, ssh_options=a.ssh_option or [], kex=a.kex).validate()
        a.via = _add_hop(a, name, link.target_of(direct))
        st = remotes.Store.load()
    if name in st.remotes and st.remotes[name].link is None and not a.yes:
        _say(f"remote {name!r} exists (unlinked); it will be replaced by the link")
    dev = link.device()
    base = Remote(name=name, host=a.host, port=a.port, jump=a.jump, runtime=a.runtime, gpus=a.gpus,
                  workdir=a.workdir, ssh_options=a.ssh_option or [], kex=a.kex, via=a.via).validate()
    if a.via:
        via = st.get(a.via)
        if via.is_local:
            raise link.LinkError("--via takes an SSH remote")
        updated = link.allow_jump(via, link.target_of(base))
        if updated is not via:
            st.remotes[via.name] = updated
            st.save()
            _say(f"{via.name} now lets this device through to {link.target_of(base)}")
    perms = _choose(f"Link this device ({dev['name']}) to {a.host}:", {}, a)
    if perms is None:
        print("cancelled")
        return 1

    # 1. Pin the host key ssh already trusts (or let the login below ask, once).
    seeded = link.seed_pins(replace(base, identity=a.identity), f"lumy-{name}", link.pin_file(name))
    if not seeded:
        _say("no known host key for it yet: ssh will show its fingerprint; compare before accepting")
    # 2. This device's key.
    pub = link.ensure_key(name, a.key_type, a.passphrase)
    line = link.authorized_line(pub, perms["compute"], perms["share"], jump_to=jump_to)
    # 3. Install it with one normal login.
    _say(f"logging in to {a.host} once to install this device's key")
    try:
        out = link.run_bootstrap(base, link.remote_script("add", dev["id"], line, a.authorized_keys), a.identity)
    except link.TransportError as e:
        if hop_for or a.no_pairing or link.auth_methods(base, a.identity) is None:
            raise                               # not reachable / broken config: approval wouldn't help
        _say(str(e))
        _say("this device can't log in there by itself, so a device already linked has to let it in")
        return _print_request(name, a.key_type, a.passphrase)
    if "LUMY_OK" not in out:
        raise link.LinkError("the remote did not confirm the key change")
    # 4. Store the remote with only that key and the pinned host key.
    rec = link.link_record(dev["id"], perms["compute"], perms["share"], a.key_type, a.authorized_keys,
                           jump_to=jump_to)
    if hop_for:
        rec["hop_for"] = hop_for
    r = replace(base, identity=str(link.key_path(name)),
                ssh_options=link.pinned_options(name, base.ssh_options, "yes"), link=rec).validate()
    link.close_master(r)
    mode = link.verify(r)
    if a.workdir == "local":
        from .cli import local_disk
        r = replace(r, workdir=local_disk(link.SshTransport(r))).validate()
    st.remotes[name] = r
    if not hop_for and (a.default or not st.default):
        st.default = name
    st.save()
    if hop_for:
        return 0
    print(f"linked {dev['name']} -> {name} ({a.host}): {_describe(perms['compute'], perms['share'])}")
    print(f"  key {link.key_path(name)} (only on this device); host key pinned in {link.pin_file(name)}")
    if mode == "compute":
        print(f"  next: cd your-project && lumy up -r {name}")
    else:
        print(f"  next: lumy tunnel open {name} -L PORT")
    return 0


def _code_arg(value: str | None, what: str) -> str:
    if value and value != "-":
        return value
    if sys.stdin.isatty():
        print(f"paste the {what}, then Enter:", file=sys.stderr)
        return input().strip()
    return sys.stdin.read().strip()


def cmd_link_request(a) -> int:
    return _print_request(a.name, a.key_type, a.passphrase)


def _print_request(name: str, key_type: str, passphrase: bool) -> int:
    code, fp = link.make_request(name, key_type, passphrase)
    dev = link.device()
    _say("on a device already linked to the machine, run:  lumy link approve   and paste:")
    print(code, flush=True)
    _say(f"it will show {dev['name']} ({dev['id']}) and key {fp}: approve only if that matches")
    _say("then run here:  lumy link accept   and paste the reply (valid for 24 h)")
    return 0


def _approve_target(st, req: dict, chosen: str | None) -> Remote:
    """-r, else the name the new device asked for, else the default, else the only linked one, else ask."""
    if chosen:
        return st.get(chosen)
    linked = sorted(n for n, r in st.remotes.items() if r.link and not r.link.get("hop_for"))
    for name in (req.get("for"), st.default):
        if name in linked:
            return st.remotes[name]
    if len(linked) == 1:
        return st.remotes[linked[0]]
    if not linked:
        raise link.LinkError("this device isn't linked to any machine, so it can't let another one in")
    if not sys.stdin.isatty():
        raise link.LinkError(f"which machine? pass -r NAME (linked here: {', '.join(linked)})")
    for i, n in enumerate(linked, 1):
        print(f"  {i}. {n}  ({st.remotes[n].host})", file=sys.stderr)
    pick = input(f"Let {req['name']} into which one? [1-{len(linked)}] ").strip()
    if not pick.isdigit() or not 1 <= int(pick) <= len(linked):
        raise link.LinkError("no machine chosen")
    return st.remotes[linked[int(pick) - 1]]


def cmd_link_approve(a) -> int:
    req = link.parse_request(_code_arg(a.code, "pairing code"))
    if req["id"] == link.device()["id"]:
        raise link.LinkError("that code is from this device")
    r = _approve_target(remotes.Store.load(), req, a.remote)
    if r.is_local or not r.link:
        raise link.LinkError(f"{r.name} isn't linked from this device (lumy link ls)")
    print(f"device {req['name']} ({req['id']}) asks for access to {r.name} ({r.host})\n"
          f"  key {req['fingerprint']}\n  compare it with what that device printed", file=sys.stderr)
    if not a.yes:
        if not sys.stdin.isatty():
            raise link.LinkError("approving needs a terminal or --yes")
        if input("Is it the same? [y/N] ").strip().lower() not in ("y", "yes"):
            print("not approved")
            return 1
    perms = _choose(f"What may {req['name']} do on {r.name}?", {}, a)
    if perms is None:
        print("cancelled")
        return 1
    ak = a.authorized_keys or (r.link or {}).get("authorized_keys")
    line = link.authorized_line(req["pub"], perms["compute"], perms["share"],
                                {"id": req["id"], "name": req["name"]})
    via = row = None
    if r.via:
        via = remotes.Store.load().get(r.via)
        if not via.link:
            raise link.LinkError(f"{r.name} is reached through {via.name}, which isn't linked; "
                                 "pairing through it needs it linked")
        rows = link.parse_list(link.change_keys(
            via, link.remote_script("list", via.link["device"], ak=via.link.get("authorized_keys")), a.identity))
        # In a shared home the new device may already have other lines there; its hop line isn't this key.
        row = next((x for x in rows if x["id"] == req["id"] and x["key"] != req["pub"]), None)
        if row is None:
            raise link.LinkError(f"{req['name']} isn't linked to {via.name} yet: pair it with {via.name} first "
                                 f"(lumy link request on it, then lumy link approve -r {via.name} here)")
    reply = link.make_reply(r, req, perms["compute"], perms["share"], ak, via)
    if row is not None:
        hp = link.target_of(r)
        if hp not in row["jump_to"]:
            vline = link.authorized_line(row["key"], row["compute"], row["share"],
                                         {"id": row["id"], "name": row["name"]}, jump_to=[*row["jump_to"], hp])
            out = link.change_keys(via, link.remote_script("add", row["id"], vline,
                                                           via.link.get("authorized_keys")), a.identity)
            if "LUMY_OK" not in out:
                raise link.LinkError(f"{via.name} did not confirm the key change")
            _say(f"{via.name} now lets {req['name']} through to {hp}")
    out = link.change_keys(r, link.remote_script("add", req["id"], line, ak), a.identity)
    if "LUMY_OK" not in out:
        raise link.LinkError("the remote did not confirm the key change")
    _say(f"approved {req['name']} on {r.name}: {_describe(perms['compute'], perms['share'])}")
    _say(f"on {req['name']}, run:  lumy link accept   and paste:")
    print(reply, flush=True)
    _say(f"undo any time: lumy link revoke {r.name} {req['id']}")
    return 0


def cmd_link_accept(a) -> int:
    r, mode = link.accept_reply(_code_arg(a.reply, "reply"))
    st = remotes.Store.load()          # after: pairing may have updated the hop in front
    st.remotes[r.name] = r
    if a.default or not st.default:
        st.default = r.name
    st.save()
    print(f"linked {link.device()['name']} -> {r.name} ({r.host}): "
          f"{_describe(r.link['compute'], r.link['share'])}")
    print(f"  next: cd your-project && lumy code -r {r.name}" if mode == "compute"
          else f"  next: lumy tunnel open {r.name} -L PORT")
    return 0


def cmd_link_ls(a) -> int:
    st = remotes.Store.load()
    rows = [r for r in st.remotes.values() if r.link]
    for r in rows:
        mark = "*" if r.name == st.default else " "
        hop = f"  (pass-through for {r.link['hop_for']})" if r.link.get("hop_for") else ""
        print(f"{mark} {r.name:<12} {r.host:<28} compute={'on' if r.link['compute'] else 'off':<4}"
              f"share={'on' if r.link['share'] else 'off':<4} since {r.link.get('linked', '?')[:10]}{hop}")
    if not rows:
        print("no linked machines (lumy link add USER@HOST)")
    return 0


def _linked(name: str) -> Remote:
    r = remotes.Store.load().get(name)
    if not r.link:
        raise link.LinkError(f"{name} is not linked (lumy link add {r.host or 'USER@HOST'} --name {name})")
    return r


def cmd_link_edit(a) -> int:
    st = remotes.Store.load()
    r = _linked(a.name)
    perms = _choose(f"Permissions for this device on {a.name}:", r.link, a)
    if perms is None:
        print("cancelled")
        return 1
    if perms == {k: r.link[k] for k, _ in link.PERMS}:
        print("unchanged")
        return 0
    pub = link.ensure_key(a.name, r.link.get("key_type", "ed25519"))
    line = link.authorized_line(pub, perms["compute"], perms["share"], jump_to=r.link.get("jump_to") or ())
    out = link.change_keys(r, link.remote_script("add", r.link["device"], line, r.link.get("authorized_keys")),
                           a.identity)
    if "LUMY_OK" not in out:
        raise link.LinkError("the remote did not confirm the key change")
    r = replace(r, link={**r.link, **perms}).validate()
    link.close_master(r)
    link.verify(r)
    st.remotes[a.name] = r
    st.save()
    print(f"{a.name}: {_describe(perms['compute'], perms['share'])}")
    return 0


def cmd_link_devices(a) -> int:
    r = _linked(a.name)
    out = link.change_keys(r, link.remote_script("list", r.link["device"], ak=r.link.get("authorized_keys")),
                           a.identity)
    rows = link.parse_list(out)
    for d in rows:
        me = " (this device)" if d["id"] == r.link["device"] else ""
        print(f"{d['id']}  {d['name']:<20} compute={'on' if d['compute'] else 'off':<4}"
              f"share={'on' if d['share'] else 'off':<4}{me}")
    if not rows:
        print("no linked devices")
    return 0


def cmd_link_revoke(a) -> int:
    r = _linked(a.name)
    out = link.change_keys(r, link.remote_script("remove", a.device, ak=r.link.get("authorized_keys")),
                           a.identity)
    if "LUMY_OK" not in out:
        raise link.LinkError("the remote did not confirm the key change")
    print(f"revoked device {a.device} on {a.name}")
    _say("new connections from it are refused; one it already has open stays up until it disconnects "
         "(idle ones close within 10 min; sshd only checks keys at login)")
    return 0


def _own_hop(st, r: Remote) -> Remote | None:
    """The pass-through `link add --via USER@HOST` made for r, if nothing else goes through it."""
    hop = st.remotes.get(r.via) if r.via else None
    if not hop or not hop.link or hop.link.get("hop_for") != r.name:
        return None
    return None if any(o.via == hop.name and o.name != r.name for o in st.remotes.values()) else hop


def _remove_script(r: Remote) -> str:
    pub = Path(f"{link.key_path(r.name)}.pub")
    return link.remote_script("remove", r.link["device"], ak=r.link.get("authorized_keys"),
                              key=pub.read_text().split()[1] if pub.is_file() else None)


def _drop_hop(hop: Remote, identity: str | None) -> None:
    """Gone already if it shares the target's home (the target's removal took both lines); else one login."""
    link.close_master(hop)
    try:
        link.verify(hop)
    except link.LinkError as e:
        if "Permission denied" in str(e):
            return
    _say(f"removing the pass-through key on {hop.host} needs one normal login")
    if "LUMY_OK" not in link.run_bootstrap(hop, _remove_script(hop), identity):
        raise link.LinkError(f"{hop.host} did not confirm the key change")


def cmd_link_rm(a) -> int:
    st = remotes.Store.load()
    r = _linked(a.name)
    hop = None if a.local_only else _own_hop(st, r)
    if not a.local_only:
        script = (_remove_script(hop) if hop else "") + _remove_script(r)
        if "LUMY_OK" not in link.change_keys(r, script, a.identity):
            raise link.LinkError("the remote did not confirm; nothing removed here (--local-only to force)")
    link.close_master(r)
    if hop:
        try:
            _drop_hop(hop, a.identity)
        except (link.LinkError, link.TransportError, OSError) as e:
            _say(f"could not remove the pass-through key on {hop.host}: {e}; forgetting it here anyway "
                 f"(its line on {hop.host} lets this device through to {r.name} only)")
    if hop:
        for p in (link.key_path(hop.name), Path(f"{link.key_path(hop.name)}.pub"), link.pin_file(hop.name)):
            p.unlink(missing_ok=True)
        del st.remotes[hop.name]
    elif r.via and r.via in st.remotes and not a.local_only:
        hp = link.target_of(r)
        if not any(o.via == r.via and o.name != r.name and link.target_of(o) == hp for o in st.remotes.values()):
            try:
                st.remotes[r.via] = link.allow_jump(st.remotes[r.via], hp, add=False)
            except (link.LinkError, remotes.RemoteError, OSError) as e:
                _say(f"could not take back the jump permission on {r.via}: {e}")
    for p in (link.key_path(a.name), link.key_path(a.name).with_suffix(".pub"), link.pin_file(a.name)):
        p.unlink(missing_ok=True)
    del st.remotes[a.name]
    if st.default == a.name:
        st.default = None
    st.save()
    print(f"unlinked {a.name}" + (" (here only; its key line is still on the remote)" if a.local_only else ""))
    return 0


def cmd_share(a) -> int:
    r = remotes.Store.load().get(a.remote)
    if r.is_local:
        raise tunnel.TunnelError("sharing needs an SSH remote")
    if not r.may_share:
        raise link.LinkError(f"device sharing is off for this device on {r.name} (lumy link edit {r.name})")
    spec = f"R:{a.as_port or a.port}:127.0.0.1:{a.port}"
    fwd = [tunnel.parse_forward(spec)]
    if a.background:
        info = tunnel.start_background(a.name or f"share-{a.port}", r, fwd, [spec])
        print(f"sharing localhost:{a.port} as {r.name} 127.0.0.1:{a.as_port or a.port} (pid {info['pid']})")
        return 0
    _say(f"sharing localhost:{a.port} as {r.name} 127.0.0.1:{a.as_port or a.port} (Ctrl-C to stop)")
    return tunnel.run_forever(tunnel.tunnel_argv(r, fwd))


def register(sub) -> None:
    lk = sub.add_parser("link", help="pair this device with a machine (per-device key + permissions)")
    ls = lk.add_subparsers(dest="link_cmd", required=True)

    def perm_flags(p, edit: bool):
        for k, _ in link.PERMS:
            p.add_argument(f"--{k}", dest=k, action=argparse.BooleanOptionalAction, default=None,
                           help=f"{'set' if edit else 'default on'}: {k}")
        p.add_argument("--yes", action="store_true", help="no checkboxes: take defaults/flags")
        p.add_argument("--identity", help="key for the one normal login (default: your usual ssh auth)")

    la = ls.add_parser("add", help="log in once, install this device's key, pin the host")
    la.add_argument("host", help="user@host or an ~/.ssh/config alias")
    la.add_argument("--name")
    la.add_argument("--port", type=int)
    la.add_argument("--via", metavar="REMOTE|USER@HOST",
                    help="reach it through another remote (chains), or USER@HOST: a pass-through set up for it")
    la.add_argument("--jump", help="ssh -J with your own ssh setup for that hop")
    la.add_argument("-o", "--ssh-option", action="append")
    la.add_argument("--runtime", default="auto", choices=remotes.RUNTIMES)
    la.add_argument("--gpus", default="auto", choices=remotes.GPUS)
    la.add_argument("--workdir", default=".lumy",
                    help="where lumy keeps its copies there (~-relative or absolute); `local`: its local disk "
                         "(/var/tmp/lumy-<uid>, for small or network homes)")
    la.add_argument("--kex", default="pq", choices=remotes.KEX_MODES,
                    help="pq (default): post-quantum hybrid key exchange only; prefer; classic")
    la.add_argument("--key-type", default="ed25519", choices=("ed25519", "ed25519-sk"),
                    help="ed25519-sk: FIDO security key (touch to use; can't be copied off it)")
    la.add_argument("--passphrase", action="store_true", help="protect the device key with a passphrase")
    la.add_argument("--authorized-keys", help="remote authorized_keys path (default ~/.ssh/authorized_keys)")
    la.add_argument("--via-authorized-keys", help="the same for a --via USER@HOST pass-through")
    la.add_argument("--default", action="store_true")
    la.add_argument("--no-pairing", action="store_true",
                    help="if the login fails, just fail (default: print a pairing code for a linked device)")
    perm_flags(la, edit=False)
    la.set_defaults(fn=cmd_link_add)

    rq = ls.add_parser("request", help="new device that can't log in: a pairing code for a linked device "
                                       "(link add does this by itself when its login fails)")
    rq.add_argument("name", help="what to call the machine here")
    rq.add_argument("--key-type", default="ed25519", choices=("ed25519", "ed25519-sk"))
    rq.add_argument("--passphrase", action="store_true")
    rq.set_defaults(fn=cmd_link_request)
    ap = ls.add_parser("approve", help="let a new device in (from a device already linked)")
    ap.add_argument("code", nargs="?", help="the pairing code (default: paste it)")
    ap.add_argument("-r", "--remote")
    ap.add_argument("--authorized-keys")
    perm_flags(ap, edit=False)
    ap.set_defaults(fn=cmd_link_approve)
    ac = ls.add_parser("accept", help="new device: finish pairing with the approver's reply")
    ac.add_argument("reply", nargs="?", help="the reply (default: paste it)")
    ac.add_argument("--default", action="store_true")
    ac.set_defaults(fn=cmd_link_accept)

    ls.add_parser("ls").set_defaults(fn=cmd_link_ls)
    le = ls.add_parser("edit", help="change what this device may do there (checkboxes)")
    le.add_argument("name")
    perm_flags(le, edit=True)
    le.set_defaults(fn=cmd_link_edit)
    for nm, fn, hlp in (("devices", cmd_link_devices, "list devices linked to that account"),
                        ("revoke", cmd_link_revoke, "unlink another device by id"),
                        ("rm", cmd_link_rm, "unlink this device")):
        p = ls.add_parser(nm, help=hlp)
        p.add_argument("name")
        if nm == "revoke":
            p.add_argument("device")
        if nm == "rm":
            p.add_argument("--local-only", action="store_true", help="forget it here without contacting it")
        p.add_argument("--identity", help="key for a normal login if this device lacks compute there")
        p.set_defaults(fn=fn)

    sh = sub.add_parser("share", help="publish a port of this device on a linked machine")
    sh.add_argument("port", type=int)
    sh.add_argument("--as", dest="as_port", type=int, help="port on the remote (default: the same)")
    sh.add_argument("-r", "--remote")
    sh.add_argument("--background", action="store_true")
    sh.add_argument("--name")
    sh.set_defaults(fn=cmd_share)
