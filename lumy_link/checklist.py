"""A small terminal checklist (no dependencies): arrows/j/k move, space or a number
toggles, `a` toggles all, enter confirms, q / Esc / Ctrl-C cancels.

Locked items are shown ticked and can't be changed. Long lists scroll.
Without a terminal (pipes, CI) the defaults are taken as they are, so every
option that is on by default stays on.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import textwrap
from dataclasses import dataclass, field

UP, DOWN = ("\x1b[A", "k"), ("\x1b[B", "j")
CANCEL = ("q", "\x03", "\x1b")
ENTER = ("\r", "\n")


@dataclass
class State:
    checked: list[bool]
    cursor: int = 0
    locked: list[bool] = field(default_factory=list)

    def __post_init__(self):
        if not self.locked:
            self.locked = [False] * len(self.checked)
        self.checked = [c or lk for c, lk in zip(self.checked, self.locked, strict=True)]

    def toggle(self, i: int) -> None:
        if not self.locked[i]:
            self.checked[i] = not self.checked[i]


def step(st: State, key: str) -> str | None:
    """Apply one key. Returns 'done', 'cancel' or None (keep going)."""
    n = len(st.checked)
    if key in UP:
        st.cursor = (st.cursor - 1) % n
    elif key in DOWN:
        st.cursor = (st.cursor + 1) % n
    elif key == " ":
        st.toggle(st.cursor)
    elif key.isdigit() and 1 <= int(key) <= n:
        st.cursor = int(key) - 1
        st.toggle(st.cursor)
    elif key == "a":
        free = [i for i in range(n) if not st.locked[i]]
        value = not all(st.checked[i] for i in free)
        for i in free:
            st.checked[i] = value
    elif key in ENTER:
        return "done"
    elif key in CANCEL:
        return "cancel"
    return None


def window(n: int, cursor: int, height: int) -> tuple[int, int]:
    """The [start, end) slice of items to show so the cursor stays visible."""
    if n <= height:
        return 0, n
    start = min(max(cursor - height // 2, 0), n - height)
    return start, start + height


def _lines(title: str, labels: list[str], st: State, height: int) -> list[str]:
    start, end = window(len(labels), st.cursor, height)
    out = [title]
    out.append(f"    ↑ {start} more" if start else "")
    for i in range(start, end):
        mark = "x" if st.checked[i] else " "
        lock = "  (needed)" if st.locked[i] else ""
        out.append(f"  {'>' if i == st.cursor else ' '} [{mark}] {i + 1}. {labels[i]}{lock}")
    rest = len(labels) - end
    out.append(f"    ↓ {rest} more" if rest else "")
    out.append("  up/down move · space toggle · a all · enter confirm · q cancel")
    return out


_ITEM = re.compile(r"^\s*[> ] \[[x ]\] \d+\. ")


def fit(lines: list[str], width: int) -> list[str]:
    """Wrap to the terminal ourselves: rows the terminal wraps would throw the redraw off."""
    width = max(width - 1, 10)
    rows = []
    for line in lines:
        m = _ITEM.match(line)
        indent = " " * (m.end() if m else len(line) - len(line.lstrip()))
        rows += textwrap.wrap(line, width, subsequent_indent=indent, drop_whitespace=False,
                              break_on_hyphens=False) or [""]
    return [r.rstrip() for r in rows]


def _render(lines: list[str], prev_rows: int, out) -> int:
    rows = fit(lines, shutil.get_terminal_size().columns)
    if prev_rows:
        out.write(f"\x1b[{prev_rows}A\r")
    out.write("\x1b[J")                        # clear the old frame, however tall it was
    for row in rows:
        out.write(row + "\n")
    out.flush()
    return len(rows)


def checklist(title: str, labels: list[str], defaults: list[bool],
              locked: list[bool] | None = None) -> list[bool] | None:
    """Ask; returns the final checks, or None if cancelled."""
    st = State(checked=list(defaults), locked=list(locked or []))
    if not labels or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return st.checked
    try:
        import termios
        import tty
    except ImportError:                       # no termios (Windows): numbered prompt
        return _prompt(title, labels, st)
    height = max(3, min(len(labels), shutil.get_terminal_size().lines - 5))
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    out = _CRLF(sys.stdout)
    try:
        tty.setraw(fd)
        out.write("\x1b[?25l")                # hide cursor
        shown = _render(_lines(title, labels, st, height), 0, out)
        while True:
            key = os.read(fd, 8).decode(errors="ignore")
            res = step(st, key)
            if res == "cancel":
                return None
            shown = _render(_lines(title, labels, st, height), shown, out)
            if res == "done":
                return st.checked
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.write("\x1b[?25h")
        out.flush()


class _CRLF:
    """Raw mode doesn't turn \\n into \\r\\n."""
    def __init__(self, out):
        self.out = out

    def write(self, s):
        self.out.write(s.replace("\n", "\r\n"))

    def flush(self):
        self.out.flush()


def _prompt(title, labels, st):
    while True:
        print(title)
        for i, (label, c) in enumerate(zip(labels, st.checked, strict=True)):
            print(f"  [{'x' if c else ' '}] {i + 1}. {label}{'  (needed)' if st.locked[i] else ''}")
        ans = input("numbers to toggle, enter to confirm, q to cancel: ").strip()
        if not ans:
            return st.checked
        if ans == "q":
            return None
        for tok in ans.replace(",", " ").split():
            step(st, tok)
