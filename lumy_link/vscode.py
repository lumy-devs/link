"""`code serve-web` in the project env, reached over the lumy link instead of
Microsoft's tunnel relay. The token is read from stdin, never argv."""
from __future__ import annotations

import os
import re
import secrets
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from .remotes import store_path

Q = shlex.quote
CONTAINER_PORT = 9800
LOCAL_PORT = 9800
LICENSE_URL = "https://aka.ms/vscode-server-license"
API = "https://update.code.visualstudio.com/api/update/cli-alpine-$A/stable/latest"
READY = "Web UI available at"
_TOKEN = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_PORT_LINE = re.compile(r"^LUMY_VSCODE_PORT (\d{1,5})$", re.MULTILINE)


class VscodeError(RuntimeError):
    pass


def _state_file(project: str) -> Path:
    return store_path().parent / "projects" / f"{project}.vscode.yaml"


def load_state(project: str) -> dict:
    f = _state_file(project)
    return (yaml.safe_load(f.read_text()) or {}) if f.is_file() else {}


def save_state(project: str, state: dict) -> None:
    f = _state_file(project)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(yaml.safe_dump(state))
    tmp.replace(f)


def token_for(project: str) -> str:
    st = load_state(project)
    if not _TOKEN.match(str(st.get("token", ""))):
        st["token"] = secrets.token_urlsafe(24)
        save_state(project, st)
    return st["token"]


def _license_file() -> Path:
    return store_path().parent / "vscode-license.yaml"


def ensure_license(accept_flag: bool) -> None:
    if _license_file().is_file():
        return
    if not accept_flag:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise VscodeError(f"VS Code Server comes with Microsoft's license terms ({LICENSE_URL}); "
                              "rerun with --accept-license to accept them")
        print(f"VS Code Server is Microsoft software under its license terms:\n  {LICENSE_URL}\n"
              "and Microsoft's privacy statement (lumy starts it with telemetry off).", file=sys.stderr)
        if input("Accept them for this device? [y/N] ").strip().lower() not in ("y", "yes"):
            raise VscodeError("license not accepted")
    f = _license_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(yaml.safe_dump({"accepted": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 "license": LICENSE_URL}))


def install_script(workspace: str) -> str:
    return f"""set -e
D={workspace}/.lumy/vscode
mkdir -p "$D/bin"
chmod 755 "$D" "$D/bin"
[ -f "$D/.gitignore" ] || printf '*\n' > "$D/.gitignore"
[ -x "$D/bin/code" ] && exit 0
[ "$(uname -s)" = Linux ] || {{ echo "lumy: VS Code over lumy needs a Linux remote" >&2; exit 1; }}
case "$(uname -m)" in
  x86_64|amd64) A=x64 ;; aarch64|arm64) A=arm64 ;; armv7l) A=armhf ;;
  *) echo "lumy: the VS Code CLI has no build for $(uname -m)" >&2; exit 1 ;;
esac
fetch() {{
  if command -v curl >/dev/null 2>&1; then curl -fsSL "$1"
  elif command -v wget >/dev/null 2>&1; then wget -qO- "$1"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import sys, urllib.request; sys.stdout.buffer.write(urllib.request.urlopen(sys.argv[1]).read())' "$1"
  else echo "lumy: need curl, wget or python3 on the remote to fetch VS Code" >&2; return 1; fi
}}
echo "lumy: fetching the VS Code CLI ($A)" >&2
J=$(fetch "{API}") || {{ echo "lumy: could not reach the VS Code update API" >&2; exit 1; }}
J=$(printf '%s' "$J" | tr -d '\\n')
URL=$(printf '%s' "$J" | sed -n 's/.*"url" *: *"\\([^"]*\\)".*/\\1/p')
SUM=$(printf '%s' "$J" | sed -n 's/.*"sha256hash" *: *"\\([0-9a-f]\\{{64\\}}\\)".*/\\1/p')
case "$URL" in
  https://*.microsoft.com/*|https://*.visualstudio.com/*) ;;
  *) echo "lumy: unexpected download URL from the VS Code update API" >&2; exit 1 ;;
esac
[ -n "$SUM" ] || {{ echo "lumy: no checksum from the VS Code update API" >&2; exit 1; }}
T=$(mktemp -d "$D/.dl.XXXXXX")
fetch "$URL" > "$T/cli.tgz" || {{ rm -rf "$T"; echo "lumy: could not download the VS Code CLI" >&2; exit 1; }}
if command -v sha256sum >/dev/null 2>&1; then HAVE=$(sha256sum "$T/cli.tgz" | cut -d' ' -f1)
else HAVE=$(shasum -a 256 "$T/cli.tgz" | cut -d' ' -f1); fi
if [ "$HAVE" != "$SUM" ]; then rm -rf "$T"; echo "lumy: VS Code CLI checksum mismatch" >&2; exit 1; fi
tar xzf "$T/cli.tgz" -C "$T" code
chmod 755 "$T/code"
mv "$T/code" "$D/bin/code"
rm -rf "$T"
"""


_ALIVE = ('alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null && '
          '{ grep -q serve-web "/proc/$1/cmdline" 2>/dev/null || '
          'ps -p "$1" -o args= 2>/dev/null | grep -q serve-web; }; }')

_STATE_DIR = ('B="$LUMY_WORKSPACE/.lumy/vscode"; S="$B/data"\n'
              'if ! { mkdir -p "$S" 2>/dev/null && [ -w "$S" ]; }; then S="$HOME/.lumy-vscode"; fi\n')


def serve_script(bind: str, port: int, launch_rel: str) -> str:
    """Prints `LUMY_VSCODE_PORT <port>`; reuses a running server if the token matches."""
    if bind not in ("0.0.0.0", "127.0.0.1"):
        raise VscodeError(f"bad bind {bind!r}")
    folder = '"$LUMY_WORKSPACE"' + (f"/{Q(launch_rel)}" if launch_rel else "")
    serve = ('echo $$ > "$1/pid"; exec "$2/bin/code" serve-web '
             f'--host {bind} --port {int(port)} --connection-token-file "$1/token" '
             '--accept-server-license-terms --disable-telemetry '
             '--server-data-dir "$1/server" --cli-data-dir "$1/cli" --default-folder "$3"')
    return "set -e\n" + _STATE_DIR + f"""mkdir -p "$S"; chmod 700 "$S"
umask 077
{_ALIVE}
cat > "$S/token.new"
pid=$(cat "$S/pid" 2>/dev/null || true)
if alive "$pid" && cmp -s "$S/token" "$S/token.new"; then
  rm -f "$S/token.new"; echo "lumy: VS Code is already running" >&2
else
  if alive "$pid"; then kill "$pid"; sleep 1; fi
  mv "$S/token.new" "$S/token"
  : > "$S/log"
  nohup sh -c {Q(serve)} sh "$S" "$B" {folder} > "$S/log" 2>&1 < /dev/null &
  echo "lumy: starting VS Code" >&2
fi
i=0
until grep -q {Q(READY)} "$S/log" 2>/dev/null; do
  i=$((i+1)); sleep 0.5
  if [ $i -gt 60 ] || ! alive "$(cat "$S/pid" 2>/dev/null)"; then
    echo "lumy: VS Code did not start; its log:" >&2; tail -20 "$S/log" >&2; exit 1
  fi
done
echo "LUMY_VSCODE_PORT $(sed -n 's#.*{READY} http://[^:]*:\\([0-9][0-9]*\\).*#\\1#p' "$S/log" | tail -1)"
"""


def stop_script() -> str:
    return _STATE_DIR + _ALIVE + '\npid=$(cat "$S/pid" 2>/dev/null || true)\n' \
        'if alive "$pid"; then kill "$pid" && echo "lumy: stopped VS Code" >&2; ' \
        'else echo "lumy: VS Code was not running" >&2; fi\n'


def parse_port(stdout: str) -> int:
    m = _PORT_LINE.findall(stdout)
    if not m:
        raise VscodeError("VS Code started but did not report its port")
    return int(m[-1])


def tunnel_name(project: str) -> str:
    return f"code-{project}"[:41].rstrip("-")


def url(port: int, token: str) -> str:
    return f"http://127.0.0.1:{port}/?tkn={token}"
