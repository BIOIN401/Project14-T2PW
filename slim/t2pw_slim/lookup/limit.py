"""One request limit per host for the whole machine, and a KEGG refusal waited out (jobs 134, 138). The state is one small
file per host. Standard library only and no package import, so a script may load this file alone beside an older tree."""
from __future__ import annotations

import contextlib
import math
import os
import re
import time
from typing import Any, Callable, Dict, Iterator, Optional

try:
    import msvcrt  # Windows file locks; the OS frees them when a process dies
except ImportError:
    msvcrt = None

KEGG = "rest.kegg.jp"
GATED = {KEGG: 0.5}  # host -> seconds between two requests of the machine; KEGG allows 3 a second and we stay under it
FIRST_WAIT, LONGEST_WAIT = 30.0, 240.0  # seconds a refusing host stays closed; each refused probe doubles it
BUDGET = 480.0  # seconds one Gate (one run) waits for closed hosts in all: 30, 60, 120, 240
FORGET = 600.0  # a closed time this long past is forgotten
SLOT_AHEAD = 30.0  # processes book one turn at a time: a slot further ahead is left from before a restart
POLL = 1.0  # how often a process that waits looks again
LOCK_TRIES = 100  # 10 ms apart, so about 1.5 s at most; then the request goes on without the limit

Reply = tuple  # (status, headers, body)


def _shut(s: list, now: float) -> Optional[float]:
    """The one test of a saved closed time: seconds until it (0 or less: a probe is due), None when there is none to keep.
    One further ahead than any wait is left from before a restart (the clock starts again)."""
    ahead = s[1] - now
    return ahead if s[2] > 0 and -FORGET < ahead <= LONGEST_WAIT + 1 else None  # + 1: rounding


class Gate:
    """``turn`` paces a host. ``send`` paces a ``hosts`` host and holds every process while it refuses (HTTP 403)."""

    def __init__(self, folder: str, hosts: Optional[Dict[str, float]] = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.folder, self.hosts = str(folder), GATED if hosts is None else hosts
        self.clock, self.sleep, self.left = clock, sleep, BUDGET  # monotonic is one clock for all processes

    @contextlib.contextmanager
    def _locked(self, name: str, tries: int) -> Iterator[Optional[int]]:
        """The open, locked file of ``name``, or None when it or its lock cannot be had."""
        fd = None
        try:
            if msvcrt:
                os.makedirs(self.folder, exist_ok=True)
                fd = os.open(os.path.join(self.folder, re.sub(r"[^a-z0-9.-]", "_", name.lower())[:100]),
                             os.O_RDWR | os.O_CREAT | os.O_BINARY)
                for left in reversed(range(tries)):
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # locks byte 0; nothing has moved the position yet
                        break
                    except OSError:
                        if not left:
                            os.close(fd)
                            fd = None
                            break
                        self.sleep(0.01)
        except OSError:
            if fd is not None:
                os.close(fd)
                fd = None
        try:
            yield fd
        finally:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                os.close(fd)

    def _state(self, host: str, change: Callable[[list, float], Any] = lambda s, now: None) -> Optional[tuple]:
        """(what ``change`` returned, [next slot, closed until, closed for]) of ``host``; None if the file cannot be had."""
        with self._locked("host_" + host, LOCK_TRIES) as fd:
            if fd is None:
                return None
            try:
                try:
                    s = [float(x) for x in os.read(fd, 96).split()]
                    s = s if len(s) == 3 and all(map(math.isfinite, s)) else [0.0, 0.0, 0.0]
                except ValueError:  # a damaged file
                    s = [0.0, 0.0, 0.0]
                old = list(s)
                got = change(s, self.clock())
                if s != old:
                    os.lseek(fd, 0, os.SEEK_SET)
                    os.write(fd, (b"%.6f %.6f %.6f" % tuple(s)).ljust(96))
                return got, s
            except OSError:
                return None

    def turn(self, host: str, gap: float) -> float:
        """Book the machine's next request to ``host`` and return the seconds until it; 0 if the file cannot be had."""
        def book(s: list, now: float) -> float:
            at = now if s[0] - now > SLOT_AHEAD else max(now, s[0] + gap)
            s[0] = at
            return at - now
        got = self._state(host, book)
        return got[0] if got else 0.0

    def _closed(self, host: str) -> Optional[float]:
        """Seconds the host stays closed (0 or less: a probe is due), None when it is open."""
        got = self._state(host)
        return _shut(got[1], self.clock()) if got else None

    def _paced(self, host: str, call: Callable[[], Reply]) -> Optional[Reply]:
        """call() at this process's turn; None, nothing sent, if the host was closed while it waited for the turn."""
        delay = self.turn(host, self.hosts[host])
        if delay:
            self.sleep(delay)
            if (self._closed(host) or 0) > 0:
                return None
        return call()

    def _wait(self, seconds: float) -> bool:
        if seconds > self.left:
            return False
        self.sleep(seconds)
        self.left -= seconds
        return True

    def _charge(self, host: str) -> bool:
        """After a refusal of its own request a Gate waits FIRST_WAIT of its budget whatever the state file says, so no
        round after a refusal is free. False: the host stays closed longer than the budget lasts, give up."""
        return (self._closed(host) or 0) <= self.left and self._wait(FIRST_WAIT)

    def send(self, host: str, call: Callable[[], Reply]) -> Reply:
        """What call() answers, asked at the machine's pace. A 403 closes the host for every process: all hold, then one
        request goes through as the probe, and a refused probe doubles the time. The 403 comes back only when this Gate's
        waiting is used up."""
        refused: Reply = (403, {}, b"")
        while True:
            ahead = self._closed(host)
            if ahead is None:
                reply = self._paced(host, call)
                if reply is None:
                    continue
                if reply[0] != 403:
                    return reply

                def close(s: list, now: float) -> None:  # only the first refusal sets the time; the others in flight do not add
                    if _shut(s, now) is None:
                        s[1], s[2] = now + FIRST_WAIT, FIRST_WAIT
                if not self._state(host, close) or not self._charge(host):
                    return reply
                continue
            if ahead > 0:
                if ahead > self.left:
                    return refused
                self._wait(min(ahead, POLL))  # short naps: another process's probe may open the host early
                continue
            with self._locked("probe_" + host, 1) as mine:
                if mine is None:  # another process is probing
                    if not self._wait(POLL):
                        return refused
                    continue
                ahead = self._closed(host)
                if ahead is None or ahead > 0:  # it opened, or closed again, while we took the lock
                    continue
                reply = self._paced(host, call)
                if reply is None:
                    continue

                def judge(s: list, now: float) -> None:
                    if reply[0] in (200, 400, 404):  # the host answered
                        s[1], s[2] = 0.0, 0.0
                    else:  # refused: twice as long; no answer at all: the same again
                        s[2] = max(FIRST_WAIT, min(s[2] * (2 if reply[0] == 403 else 1), LONGEST_WAIT))
                        s[1] = now + s[2]
                if not self._state(host, judge) or reply[0] != 403 or not self._charge(host):
                    return reply

    def opener(self, inner: Callable[..., Reply]) -> Callable[..., Reply]:
        """``inner(url, headers, timeout)`` behind this limit, for the hosts in ``hosts``: for a tree without it."""
        def send(url: str, headers: dict, timeout: float) -> Reply:
            host = url.split("://", 1)[-1].split("/", 1)[0]
            call = lambda: inner(url, headers, timeout)  # noqa: E731
            return self.send(host, call) if host in self.hosts else call()
        return send
