# lumy-link

Remote dev over plain SSH: pair a device once, then run code, dev containers and VS Code on any machine with one command.

`lumy` runs your code on another machine as if it were a local virtualenv.
From a laptop (or any device with OpenSSH), one command copies the project
over, builds or reuses a container from the project's own environment file
(devcontainer, uv, conda, pip, Dockerfile), and drops you into it with its
ports forwarded back. It is a client only: the machines just need `sshd`.

```bash
uv tool install git+https://github.com/lumy-devs/link   # or: pipx install ...
```

```bash
lumy link add me@gpu.example.org --name gpu # once per device: log in once, pick permissions
cd my-project
lumy up                                     # sync, build if needed, shell inside
lumy run -- python train.py --epochs 3      # or one command
lumy run -d -- python train.py              # or as a job you can leave running
eval "$(lumy activate)"                     # or: python/pip/pytest now run remotely
lumy code                                   # VS Code in the browser, inside the env
```

Nothing has to be installed on the remote except `sshd` and either docker or
podman. Without a container runtime, uv, conda/micromamba and pip
environments are created directly on the host instead.

## Which command for what

| Command | What it does | Typically |
|---|---|---|
| `lumy link` | Pairs *this device* with a machine, once: a key of its own there, the machine's host key pinned here, and what this device may do (compute, sharing). | first, once per device and machine |
| `lumy remote` | The machines lumy knows, linked or not: list, set the default, check what they have. `remote add` stores one you reach with your own ssh setup instead (no per-device limits). | now and then |
| `lumy up` | Your project there: sync, build or reuse its environment, then a shell inside it. | starting work |
| `lumy run` | The same, for one command; `-d` leaves it running as a job. | training, tests |
| `lumy code` | The same, with VS Code in the browser running inside the environment. | editing |
| `lumy shell` | A shell in the environment as it already is: no sync, no build. | a quick look |
| `lumy tunnel` | Only port forwards between this device and the machine, no project. | a notebook, a database, a web UI on it |
| `lumy share` | The other way round: one port of this device, reachable on the machine. | let the machine call a local server |

`up`, `run` and `code` all copy the project first; `shell` and `tunnel` never
touch files. Everything except `link` and `remote` needs compute or sharing
switched on for this device (`lumy link edit NAME`).

```bash
# once
lumy link add me@gpu.example.org --name gpu
lumy link add me@inner.example.org --via me@login.example.org   # only reachable through a login node
lumy remote default gpu

# a project, here or anywhere
lumy up                                   # the project you're in
lumy up ~/src/thesis                      # another one, without cd
lumy code ~/src/thesis/paper              # VS Code opened at a subfolder
lumy run -C ~/src/thesis -r inner -- pytest -x
lumy shell                                # back into the running env

# a folder that already lives on the remote (nothing synced)
lumy up gpu:~/thesis                 # its env, a shell in that folder
lumy code :~/thesis                       # the same on the default remote, in VS Code
lumy run -C gpu:~/thesis --pull results.csv -- python eval.py   # results.csv lands here
lumy up --remote-path ~/thesis            # or: sync this project into that folder there

# only the network
lumy tunnel open gpu -L 8888              # its localhost:8888 on yours
lumy tunnel open gpu -L 15432:db:5432 --background
lumy share 3000                           # your :3000 on gpu's localhost:3000
```

A PATH (`up`, `code`, `shell`) or `-C DIR` (any command, before or after its
name) works as if you had `cd`ed there: lumy finds the project around it (git
top level, else the nearest environment file) and starts the shell, command or
VS Code in that folder.

Written `REMOTE:PATH` (or `:PATH` for the default remote) it means a folder on
the remote, scp-style: `~/x`, `x` (both under the remote home) or `/x`. lumy
uses that folder as it is, syncs nothing, and builds the environment from the
files it finds there (devcontainer, `pyproject.toml`, `environment.yml`,
`requirements.txt`, `Dockerfile`, `.lumy/dev.yaml`). `--pull` then copies into
the current folder here. To keep *syncing* a local project but choose where its
copy lives, use `--remote-path ~/x` or `remote_path:` in `.lumy/dev.yaml`
(`down --purge` never deletes such a folder).

## Linking a device

`lumy link add USER@HOST` pairs *this* device with a machine:

```
$ lumy link add me@gpu.example.org --name gpu
Link this device (laptop) to me@gpu.example.org:
  > [x] 1. Compute: run code, shells and containers there (lumy up / run)
    [x] 2. Device sharing: publish this device's ports there (reverse tunnels)
  up/down move · space toggle · enter confirm · q cancel
lumy: logging in to me@gpu.example.org once to install this device's key
linked laptop -> gpu (me@gpu.example.org): tunnels to its loopback; compute on; sharing on
```

1. **One normal login** (your password, agent, existing key or 2FA) is used to install a
   key that is made on, and never leaves, this device (`~/.config/lumy/keys/`, mode 600;
   `--key-type ed25519-sk` puts it on a FIDO security key instead, `--passphrase` encrypts it).
2. **The host key that login verified is pinned** for the link (`HostKeyAlias=lumy-NAME`
   and its own known_hosts file, `StrictHostKeyChecking=yes`). If ssh didn't know the host
   yet, it shows the fingerprint once, as usual.
3. **The link uses only that key** (`IdentitiesOnly`), so every later `lumy` command and
   tunnel reconnects over the same link without asking, from this device only.

Both checkboxes are on by default; without a terminal, or with `--yes`, the defaults are
taken, and `--no-compute` / `--no-share` switch one off. Change them any time with
`lumy link edit NAME` (same checkboxes).

What each device may do is enforced **by the server's sshd**, through options on
that device's line in `authorized_keys`, not by this tool:

| | always | compute | device sharing |
|---|---|---|---|
| what | `-L` tunnels to the machine's own loopback (`127.0.0.1`/`localhost`) | commands, shells, containers: `lumy up/run/shell/...` | `-R` tunnels: publish this device's ports on the machine's loopback (`lumy share PORT`) |
| key options | `restrict,port-forwarding,permitopen="127.0.0.1:*",permitopen="localhost:*"` | on: `pty` · off: `command="…refuse…"` | on: `permitlisten="127.0.0.1:*",…` · off: `permitlisten="lumy-sharing-off:1"` (never matches) |

A shared port is reachable by everything on that machine's loopback, including
other linked devices through their own `-L` tunnels, which is how one device
can share a service with another. With compute **off** a device can only tunnel.
With compute **on** it has a shell as that user, so it could edit
`authorized_keys` itself: give compute to devices you trust with the account.
Agent and X11 forwarding are always off (`restrict`). Tunnels to other hosts
through the machine are refused ("administratively prohibited").

```bash
lumy link ls                      # linked machines and this device's permissions there
lumy link edit gpu                # checkboxes again (uses a normal login if compute is off)
lumy link devices gpu             # every device linked to that account; this one marked
lumy link revoke gpu DEVICE_ID    # unlink another device (lost laptop)
lumy link rm gpu                  # unlink this one: key line removed there, key deleted here
lumy share 3000 [--as 8080] [--background]   # this device's :3000 on the machine's 127.0.0.1
```

Each device has a random id (`~/.config/lumy/device.yaml`), written into its key's
comment as `lumy-device:<id>:<name>`. Linking the same device again replaces its
line, never adds a second one. Linking needs OpenSSH 7.8+ on the server
(`permitlisten`), and `--authorized-keys PATH` if its `AuthorizedKeysFile` isn't
the default.

### Pairing a device from another device

Run `lumy link add USER@HOST` on the new device either way. If it can log in
(a password or a key the machine accepts), it installs its own key and no other
device is involved: approval would protect nothing, since whoever can log in can
add keys anyway. If it can't (key-only machine, a login only your main device
has, a phone you don't want to type the password on), `link add` prints a
pairing code instead, and a device that is already linked lets it in.
`lumy link request NAME` prints such a code straight away; `--no-pairing` makes
`link add` just fail.

```bash
new$      lumy link add me@gpu.example.org   # can't log in: prints a code + key fingerprint
linked$   lumy link approve         # paste the code; compare the fingerprint; tick permissions
                                    # (it knows the machine from the code; -r NAME to choose another)
new$      lumy link accept          # paste the reply
```

The reply carries the machine's address and the host key the approving device
pinned, so the new device never trusts a host key on first sight. A reply only
works for the request it answers (nonce), once, within 24 hours. Revoking a
device refuses its new connections at once; a session it already has open
stays up until it disconnects (sshd checks keys only at login).

### Through jump hosts

A machine you can only reach through another one (or several) is linked
`--via` the hop in front of it, which is itself a remote here:

```bash
lumy link add me@bastion.example.org --name bastion
lumy link add me@gpu.example.org --name gpu --via bastion   # 2 hops
lumy link add me@inner.example.org --name inner --via gpu  # 3 hops; any depth
```

Every hop connects with its own device key, pinned host key and post-quantum
key exchange (`ssh -W` through a ProxyCommand lumy builds from that remote).
A linked hop only lets a device tunnel to its own loopback, so `--via` also
adds `permitopen="gpu.example.org:22"` for exactly that target to this device's line
on the hop; `lumy link rm gpu` takes it back. Hops can have compute off.
Pairing works the same way, one hop at a time: pair `bastion`, then `gpu`
(approving adds the permission for the new device on `bastion`).

If you only want the inner machine, give `--via` the login node's address
instead of a remote name. lumy links it as a pass-through only (no compute, no
sharing, through to that one machine) and `lumy link rm` takes it away again:

```sh
lumy link add me@inner.example.org --via me@login.example.org   # one command, two logins
```

Machines that share one home directory (university pools, clusters) are fine:
each link is its own key and line in that one `authorized_keys`, so linking
the inner machine keeps the hop's line, and `lumy link rm` removes only its own.
If your `~/.ssh/config` already sends the hop through another jump host, add
`-o ProxyJump=none` to the hop's `link add`; a `--via` remote ignores config jumps.

`--jump HOST` still passes `ssh -J` through for hops you reach with your own
ssh setup; lumy's settings then apply to the last hop only.

`lumy remote add` still exists for machines you'd rather reach with your own
ssh setup; those have no per-device limits.

## How it fits together

```
 this device                                   remote (any SSH host)
 ───────────                                   ─────────────────────
 lumy run -- CMD
   │ probe   ──ssh (shared ControlMaster)──▶  which runtime / tools / GPUs (cached 10 min)
   │ sync    ──rsync over the same conn───▶  ~/.lumy/work/<project>/        (git-tracked + untracked,
   │                                                                        .gitignore respected)
   │ ensure  ─────────────────────────────▶  image lumy-dev/<project>:<env id>  build only if the env changed
   │                                         container lumy-<project>          long-lived, workspace bind-mounted
   │         ◀── published port map ──────    ports on random 127.0.0.1 ports
   │ exec    ──ssh -L <port>:127.0.0.1:<mapped>─▶ docker exec … CMD   (stdin/tty/exit code pass through)
```

- **The environment id** is a hash of the spec files (`uv.lock`, `environment.yml`,
  `devcontainer.json`, …) plus the recipe lumy generates for them. Changing
  source code never rebuilds; changing a dependency does, once. The container
  is then recreated (warning if jobs were running), and the old image is deleted.
- **One container per project** lives until `lumy down`, so `run` is a
  `docker exec`: no start-up cost, and caches (`~/.cache`, compiled kernels) survive.
- **The project name** is the directory name plus a hash of `host:path`, so two
  clones of one repo never share a container.

## Environment detection

First match wins; `--spec KIND` or `spec:` in `.lumy/dev.yaml` overrides.

| kind | found by | container | host mode (no docker/podman) |
|---|---|---|---|
| `devcontainer` | `.devcontainer/devcontainer.json`, `.devcontainer.json` | its `image` or `build`; `postCreateCommand`, `postStartCommand`, `containerEnv`, `remoteEnv`, `remoteUser`, `forwardPorts`, `workspaceFolder`. The devcontainer CLI is used instead when the remote has it (features, compose). | not supported |
| `uv` | `pyproject.toml` (+ `uv.lock` → `--frozen`) | `python:<ver>-slim` + pinned uv; env in `/opt/venv`; project installed editable on first start | `uv sync` → `.venv` |
| `conda` | `environment.yml` | debian-slim + pinned micromamba; env in `/opt/conda`, activated for `run` and the shell | micromamba / mamba / conda → `.lumy/env` |
| `pip` | `requirements.txt` | `python:<ver>-slim`, venv in `/opt/venv` | `python3 -m venv .lumy/venv` |
| `dockerfile` | `Dockerfile` | built as is | not supported |
| `none` | — | `python:<ver>-slim` | the host as is |

The Python version comes from `.python-version`, then `requires-python`, then 3.12.
Generated images create a user with the remote user's uid/gid, so files written
in `/workspace` belong to you on the remote too (podman rootless uses
`--userns=keep-id`). GPUs are passed through when `nvidia-smi` works on the
remote (`--gpus all`, or CDI on podman); force with `--gpus all|none`.

## Commands

| | |
|---|---|
| `lumy link add USER@HOST [--name --port --jump --identity --no-compute --no-share --yes]` | pair this device (see above) |
| `lumy link ls \| edit \| devices \| revoke \| rm`, `lumy share PORT` | per-device permissions and sharing |
| `lumy remote add NAME USER@HOST [--port --identity --jump --runtime --gpus --workdir -o K=V]` | store an unlinked remote in `~/.config/lumy/remotes.yaml` (mode 600) |
| `lumy remote check [NAME]` | CPUs, RAM, disk, runtime, tools, GPUs |
| `lumy remote ssh-config` | `Host lumy-NAME` blocks for `~/.ssh/config`, so VS Code Remote-SSH, JetBrains Gateway or plain `ssh` reach the same machines |
| `lumy up [PATH \| REMOTE:PATH] [--remote-path P] [--no-shell]` | sync, ensure, shell (or just get ready); REMOTE:PATH = a folder there, no sync |
| `lumy shell [PATH]` | shell in the env, no sync |
| `lumy run [-d] [--pull PATH] -- CMD` | sync, ensure, run; `-d` returns a job id |
| `lumy jobs` / `lumy logs JOB [-f]` | detached runs; `logs -f` exits with the job's exit code |
| `lumy pull PATH…` | copy results back from the remote workspace |
| `lumy folders [--show\|--all\|--skip F\|--sync F]`, `up/run --pick` | which top-level folders sync (checkboxes, all on) |
| `lumy code [PATH] [--stop]`, `lumy up --code` | VS Code in the browser, in the env, over the link |
| `lumy ports` | container port → remote loopback port |
| `lumy status [--all]` / `lumy down [--rm\|--purge]` | containers; stop, remove (+ images), or also delete the remote copy |
| `lumy tunnel open [REMOTE] -L 8888 -L 9000:8888 -L 15432:db:5432 -R 3000 -D 1080 [--project] [--background]` | standalone tunnels that reconnect with backoff; `--project` adds this project's container ports |
| `lumy tunnel ls` / `lumy tunnel stop NAME\|--all` | background tunnels |
| `eval "$(lumy activate)"` / `deactivate` | wrap `python python3 pip uv pytest ipython jupyter` (or `--commands`) plus `lx CMD…` to run remotely; prompt shows `(lumy:REMOTE)` |

Flags shared by `up`, `shell` and `run`: `-r REMOTE`, `-C DIR|REMOTE:PATH`, `--remote-path`, `--root`, `--spec`,
`--python`, `-p PORT`, `-e K=V` (or `-e K` to pass a local value), `--gpus`,
`--cpus`, `--memory`, `--trust`, `--delete`.

The remote is chosen by `-r`, then `$LUMY_REMOTE`, then `remote:` in
`.lumy/dev.yaml`, then the stored default. `local` always means this machine
(no SSH, no copy: the project directory itself is mounted).

### Per-project settings

`.lumy/dev.yaml` (optional, safe to commit):

```yaml
remote: gpu              # a name only; how to reach it stays in your remotes.yaml
ports: [8888, 6006]      # published + forwarded on up/shell/run
env: {WANDB_MODE: offline}
gpus: auto
cpus: "8"
memory: 32g
apt: [git, build-essential]   # extra packages for generated images
sync_exclude: [data/raw, "*.ckpt"]
folder: api                   # where shells and commands start (devcontainer: workspaceFolder)
remote_path: ~/thesis         # keep the remote copy there instead of lumy's work dir
```

## Launch folder

Shells, `lumy run` and lifecycle hooks start in the folder the project names:

- **devcontainer:** `workspaceFolder`, with `${localWorkspaceFolderBasename}` and
  `${localEnv:VAR[:default]}` expanded. The project is mounted at
  `workspaceMount`'s target if set, else at `/workspaces/<dir>`; a
  `workspaceFolder` below that (`/workspaces/${localWorkspaceFolderBasename}/api`)
  opens that subfolder, one outside it (`/app`) becomes the mount point itself.
  Variables that only mean something on the local machine (`${localWorkspaceFolder}`)
  fall back to the default.
- **everything else:** `folder: api` in `.lumy/dev.yaml`.

If you're already inside the launch folder locally (`cd api/sub && lumy run …`),
you start at the same place there; from anywhere else in the project you
start in the launch folder.

## Choosing folders to sync

Every top-level folder is synced unless you untick it, so new folders are on
automatically:

```
$ lumy folders
Folders of my-project to sync (new folders are synced too):
  > [x] 1. .devcontainer  (needed)
    [x] 2. api  (needed)
    [ ] 3. data
    [x] 4. docs
  up/down move · space toggle · a all · enter confirm · q cancel
syncing 3/4 folders; skipping data
```

- `lumy up --pick` / `lumy run --pick` show the same list before syncing;
  `lumy folders --show | --all | --skip F | --sync F` without the checkboxes.
- Folders the environment needs (the devcontainer folder, its build context,
  the launch folder) are locked on. Top-level files are always synced.
- The choice is per device and per checkout, stored outside the repo
  (`~/.config/lumy/projects/<project>.yaml`), as the folders to skip.
- A skipped folder is never touched on the remote, not even by `--delete`:
  a dataset that already lives there, or results written there, stay.
- Deeper or pattern exclusions belong in `sync_exclude:` in `.lumy/dev.yaml`.
- The `local` remote mounts the project directly, so nothing is skipped there.

## VS Code

`lumy code` (or `lumy up --code`) gives you VS Code in the browser, running
inside the project's environment: its terminal, Python and extensions run
there, and it opens the launch folder. It's what `code tunnel` does, minus
Microsoft's relay:

| | `code tunnel` | `lumy code` |
|---|---|---|
| connection | Microsoft dev tunnels (Azure relay) | your lumy link (SSH, this device's key) |
| sign-in | GitHub or Microsoft account | none beyond the link; a per-project token |
| runs in | wherever you start it | the project's container or host env |

```
$ lumy code
lumy: VS Code for my-project on gpu-box, in api:
http://127.0.0.1:9800/?tkn=…
```

- lumy fetches the official VS Code CLI once per workspace (checked against
  the sha256 Microsoft's update API publishes) and runs `code serve-web` in
  the env with telemetry off. The first browser visit downloads the VS Code
  server (about 600 MB with its data, kept in `.lumy/vscode/` in the remote
  workspace, so it survives container rebuilds).
- A background tunnel (`lumy tunnel ls`, named `code-<project>`) brings it to
  `localhost:9800` here, or the next free port; the port is remembered.
- Every request needs the token: 403 without it. The token lives on this device
  (`~/.config/lumy/projects/<project>.vscode.yaml`) and reaches the server over
  stdin. In a container serve-web listens on a port published on the remote's
  loopback only; in host mode on the remote's `127.0.0.1`.
- Running `lumy code` again reuses the running server and tunnel; `--stop`
  stops both. `--local-port`, `--no-open`.
- VS Code Server is Microsoft software under its own license
  (https://aka.ms/vscode-server-license); lumy asks once per device
  (`--accept-license` for scripts).
- Linux remotes only (the CLI is a static x64/arm64/armhf binary). With a
  linked device, compute must be on.

## Ports

Container ports are published on **random loopback ports of the remote**, so
projects never collide with each other or with the remote's own services.
`up`, `shell` and `run` forward each one to the *same* port on this device
for as long as they run (a port already busy here is skipped, with the
mapping to use instead). For something that should stay reachable, e.g. a
notebook started with `run -d`:

```bash
lumy run -d -p 8888 -- jupyter lab --ip 0.0.0.0 --port 8888 --no-browser
lumy tunnel open --project --background
```

Ports accumulate: asking for one that's already published never recreates the
container; a new one does (and keeps the old ones) until `lumy down --rm`.

## Security model

- **Connecting is OpenSSH's job.** Host keys are checked exactly like plain
  `ssh`; lumy never turns that off. The ControlMaster socket directory is
  private (0700, owner checked).
- **Only your own config says where to connect.** `remotes.yaml` lives in your
  home, never in a repo. Even there, `ssh_options` that run local commands
  (`ProxyCommand`, `LocalCommand`, `PermitLocalCommand`, `KnownHostsCommand`)
  are refused; put those in `~/.ssh/config` if you really want them.
  A repository's `.lumy/dev.yaml` can only shape the environment: any other key
  is an error.
- **Running a repo means trusting its code on the remote**, as with any
  devcontainer tool. What lumy adds: devcontainer settings that reach past the
  container to the remote *host* (`runArgs`, `mounts`, `privileged`, `capAdd`,
  `securityOpt`, …) are refused until you read them and pass `--trust`, and
  `initializeCommand` (which would run on *this* device) is never run.
- **Nothing listens on the remote's network.** Published ports bind 127.0.0.1;
  they reach you only through your SSH session. `tunnel open --bind 0.0.0.0`
  shares a local end with your LAN, and says so.
- Every value put into a remote script (command arguments, env values, paths)
  goes through `shlex.quote`; the tests run hostile arguments through the real
  scripts and check they arrive verbatim.
- Detached-job output lives in the remote workspace (`.lumy/jobs/`), which
  `lumy down --purge` deletes.

## Post-quantum key exchange

Everything lumy does (shells, sync, jobs, tunnels, VS Code) runs inside SSH, so
SSH's key exchange is what keeps it private. By default (`kex: pq`) lumy
allows only the hybrid post-quantum ones, `mlkem768x25519-sha256` (ML-KEM,
FIPS 203, with X25519) and `sntrup761x25519-sha512`. Traffic someone records
today can't be decrypted later with a quantum computer, and the hybrid is
still at least as strong as X25519 if the newer half ever falls.

- `lumy remote check NAME` shows the key exchange a fresh connection used.
- Needs OpenSSH 9.0+ on both ends (ML-KEM: 9.9+). Against an older server the
  connection is refused rather than downgraded; `lumy remote kex NAME prefer`
  allows classic as a fallback, and `classic` uses OpenSSH's defaults. `lumy
  remote add` and `lumy link add` take `--kex`.
- `lumy remote ssh-config` writes the same `KexAlgorithms`, so desktop VS
  Code and plain `ssh` to `lumy-NAME` get it too.

What isn't post-quantum yet, and why that's acceptable for now:

- **Keys (device key, host key):** OpenSSH has no post-quantum signature keys
  yet. A signature only has to hold while you connect; recorded sessions stay
  safe because of the key exchange. Switch when OpenSSH ships ML-DSA keys.
- **Hashes:** SHA-256 (image digests, the VS Code CLI checksum) keeps about 128
  bits against Grover's algorithm, which is still out of reach. It's also all
  Microsoft's update API publishes.
- **The one-time downloads over HTTPS** (VS Code, base images) use whatever
  the remote's TLS library negotiates; OpenSSL 3.5+ already defaults to
  X25519MLKEM768.

## Requirements and limits

- **This device:** Python ≥ 3.11, OpenSSH client; rsync recommended (otherwise
  tar is used, which never deletes). macOS and Linux; on Windows use WSL.
- **Remote:** sshd; docker (with access for your user) or podman; for host
  mode, uv / micromamba / conda / python3 as the project needs.
- Never synced, wherever they are in the project: `.ssh`, `.gnupg`, `.aws`,
  `.azure`, `.kube`, `.docker`, `.netrc`, `.git-credentials`, `.pypirc`,
  lumy's own config (device keys) and caches (`.cache`, `node_modules`, venvs).
- Without rsync on this device (many notebook images) lumy streams a tar and
  sends only files that changed since the last sync; it never deletes there.
- Syncing in a git repo copies what git would see (tracked + untracked, minus
  ignored), not `.git` itself. `--delete` removes remote files that git no
  longer lists; outputs your code writes are otherwise left alone.
- Jobs run inside the project container: `lumy down` (or a recreate after an
  environment change) stops them, and they are marked exit 137.
- devcontainer `features` and compose-based devcontainers need the
  devcontainer CLI on the remote (`npm i -g @devcontainers/cli`).
- **Network home directories** (university pools, clusters): rootless podman
  keeps images in `~/.local/share/containers`, which there sits on NFS with a
  small quota, so builds fail ("not enough free space"). lumy notices and
  keeps its images on local disk instead, in `/var/tmp/lumy-<uid>` (only
  yours, at least 2 GB free; never RAM-backed `/tmp`). Set `LUMY_STORAGE_BASES`
  on the remote to offer other folders, e.g. a scratch disk. Your own podman
  setup is not changed; a reboot that clears `/var/tmp` only means a rebuild.
  The project copy itself lives in `~/.lumy/work` by default; on a small
  quota put it on local disk too: `lumy link add … --workdir local`, later
  `lumy remote workdir NAME local`, or per project `--remote-path local` /
  `remote_path: local` (`/var/tmp/lumy-<uid>`, yours only; `lumy pull` what you
  want to keep). It's a stored setting rather than a one-off flag so that
  `jobs`, `logs` and `down` find the copy where `up` put it.

## Testing

```bash
pip install -e '.[dev]' && ruff check . && pytest -q
LUMY_DEV_E2E=1 pytest -q tests/test_e2e.py
```

`tests/test_unit.py` runs everywhere. The e2e tests start throwaway key-only
sshds on 127.0.0.1 and drive the whole flow over them: containers with docker,
VS Code, device pairing, and the link lifecycle (compute/sharing off and refused
by the server, tunnels still up, back on, unlink).

## License

Apache-2.0. `lumy code` downloads Microsoft's VS Code CLI and server, which
come under Microsoft's own license; lumy asks you to accept it first.
