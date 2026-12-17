#!/usr/bin/env python3
"""Fail if the repo contains anything that identifies a real deployment or person.

Built-in checks (no private input needed):
  * IP addresses outside documentation, private and loopback ranges;
  * email addresses outside example domains.

Private denylist (optional): a file with one term per line (your domain, names,
handles, hostnames), passed with --denylist or LUMY_DENYLIST_FILE. It is kept
outside this repo. Hits are reported by entry number only, never by the term,
so CI logs don't leak the list.

A line containing the marker `anonymity-check: ignore` is skipped (for tests
that need a real-looking value). Every use shows up in review.

    python3 scripts/anonymity_check.py [--denylist FILE] [PATH ...]
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import re
import subprocess
import sys
from pathlib import Path

IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
IPV6 = re.compile(r"(?<![\w:])[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{0,4}){2,7}(?![\w:])")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")

ALLOWED_NETS = [ipaddress.ip_network(n) for n in (
    "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24",  # RFC 5737 documentation
    "2001:db8::/32",                                        # RFC 3849 documentation
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",        # private
    "127.0.0.0/8", "::1/128", "0.0.0.0/32", "::/128", "fe80::/10", "fc00::/7",
)]
# Example/reserved domains (RFC 2606/6761), the noreply address used in commit
# trailers, and Python package metadata.
ALLOWED_EMAIL_DOMAINS = re.compile(
    r"(^|\.)(example\.(org|com|net)|example|invalid|test|localhost)$", re.IGNORECASE)
VERSION_PREFIX = re.compile(r"[A-Za-z]/$")
IGNORE_MARKER = "anonymity-check: " + "ignore"  # split so this line is still scanned
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".pdf", ".lock"}


def _ip_allowed(text: str) -> bool:
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return True  # not an address (version string, time, hex): not our business
    return any(ip in n for n in ALLOWED_NETS if n.version == ip.version)


def scan_text(text: str, denylist: list[str]) -> list[tuple[int, str]]:
    findings = []
    lowered = [d.lower() for d in denylist]
    for lineno, line in enumerate(text.splitlines(), 1):
        if IGNORE_MARKER in line:
            continue
        for m in IPV4.finditer(line):
            if VERSION_PREFIX.search(line[:m.start()]):
                continue  # product/1.2.3.4 is a version, not an address
            if not _ip_allowed(m.group()):
                findings.append((lineno, f"IP address {m.group()}"))
        for m in IPV6.finditer(line):
            if line.count(":") >= 2 and not _ip_allowed(m.group()):
                findings.append((lineno, f"IP address {m.group()}"))
        for m in EMAIL.finditer(line):
            if not ALLOWED_EMAIL_DOMAINS.search(m.group(1)):
                findings.append((lineno, f"email address {m.group()}"))
        low = line.lower()
        for i, term in enumerate(lowered, 1):
            if term and term in low:
                findings.append((lineno, f"denylist entry #{i}"))
    return findings


def files(paths: list[str]) -> list[Path]:
    if paths:
        out = []
        for p in map(Path, paths):
            out.extend(sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p])
        return out
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"],
                            capture_output=True, text=True, check=True).stdout.split("\n")
    return [Path(f) for f in listed if f]


def load_denylist(path: str | None) -> list[str]:
    if not path:
        return []
    return [ln.strip() for ln in Path(path).read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--denylist", default=os.environ.get("LUMY_DENYLIST_FILE"))
    ap.add_argument("paths", nargs="*")
    args = ap.parse_args(argv)
    denylist = load_denylist(args.denylist)
    bad = 0
    for f in files(args.paths):
        if f.suffix.lower() in SKIP_SUFFIXES or not f.exists():
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, IsADirectoryError):
            continue
        for lineno, what in scan_text(text, denylist):
            print(f"{f}:{lineno}: {what}")
            bad += 1
    if bad:
        print(f"\n{bad} finding(s). Replace them with variables or example values.", file=sys.stderr)
        return 1
    print(f"anonymity check clean ({'with' if denylist else 'without'} private denylist)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
