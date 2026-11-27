"""Resource-aware job launcher for the screening campaign (spec §11).

Each job is one operating-system process (``python -m oncorl.v2rl.contrib.screening <stage> ...``) with thread limits
set in its environment. The launcher

* runs at most ``max_workers`` active jobs;
* starts a job only when the kernel's free-memory level (``kern.memorystatus_level``, percent) is at least
  ``start_level`` and the pressure level (``kern.memorystatus_vm_pressure_level``) is not critical (4);
* pauses the newest active job (SIGSTOP) when the level drops below ``pause_level`` or pressure is critical, and
  resumes paused jobs (SIGCONT) when the level recovers to ``resume_level``; pausing never changes a result;
* prevents duplicates with per-job lock files holding the PID (a live lock is skipped, a stale one removed);
* treats a job as done when its marker file exists (finished jobs are skipped on restart; interrupted training
  resumes from its last atomic checkpoint);
* records failures (non-zero exit or missing marker), a resource log every ``log_every`` seconds (load, free level,
  pressure, swap, active/paused jobs, system sleep events from ``kern.sleeptime``) and a JSON summary;
* holds ``caffeinate -is`` for its own lifetime on macOS.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
              "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}


@dataclass
class Job:
    name: str
    cmd: list[str]
    done: Path
    lock: Path
    log: Path
    status: str = "pending"
    returncode: int | None = None
    started: float | None = None
    finished: float | None = None
    paused_s: float = 0.0
    extra: dict = field(default_factory=dict)


def _sysctl(name: str) -> int | None:
    try:
        return int(subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip())
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def _swap_used_mb() -> float | None:
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
        part = out.split("used =")[1].split("M")[0]
        return float(part)
    except (IndexError, ValueError, OSError, subprocess.SubprocessError):
        return None


def _last_sleep_event() -> str:
    """The kernel's last sleep time (``kern.sleeptime``), cheap to read; it changes when the system sleeps."""
    try:
        out = subprocess.run(["sysctl", "-n", "kern.sleeptime"], capture_output=True, text=True, timeout=5).stdout
        return out.strip()[:120]
    except (OSError, subprocess.SubprocessError):
        return ""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


class Launcher:
    def __init__(self, jobs: list[Job], max_workers: int = 3, start_level: int = 20, pause_level: int = 10,
                 resume_level: int = 20, poll_s: float = 5.0, log_every: float = 30.0,
                 resource_log: Path | None = None, summary: Path | None = None, caffeinate: bool = True,
                 log=print):
        self.jobs, self.max_workers = jobs, int(max_workers)
        self.start_level, self.pause_level, self.resume_level = start_level, pause_level, resume_level
        self.poll_s, self.log_every = poll_s, log_every
        self.resource_log, self.summary, self.caffeinate, self.log = resource_log, summary, caffeinate, log
        self.procs: dict[str, subprocess.Popen] = {}
        self.paused: dict[str, float] = {}
        self.incidents: list[dict] = []
        self._stop = False

    # ---------------------------------------------------------------------------------------------- helpers
    def _take_lock(self, job: Job) -> bool:
        job.lock.parent.mkdir(parents=True, exist_ok=True)
        if job.lock.exists():
            try:
                pid = int(job.lock.read_text().strip() or 0)
            except ValueError:
                pid = 0
            if pid and _pid_alive(pid):
                self.log(f"skip {job.name}: already running (pid {pid})")
                job.status = "skipped-duplicate"
                return False
            job.lock.unlink()
        return True

    def _start(self, job: Job) -> None:
        job.log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **THREAD_ENV}
        f = open(job.log, "a")
        p = subprocess.Popen(job.cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        job.lock.write_text(str(p.pid))
        job.status, job.started = "running", time.time()
        self.procs[job.name] = p
        self.log(f"start {job.name} (pid {p.pid})")

    def _finish(self, job: Job, code: int) -> None:
        job.returncode, job.finished = code, time.time()
        job.status = "done" if code == 0 and job.done.exists() else "failed"
        if job.lock.exists():
            job.lock.unlink()
        self.log(f"{job.status} {job.name} (exit {code}, {job.finished - job.started:.0f}s)")

    def _resources(self) -> dict:
        return {"t": time.time(), "load1": os.getloadavg()[0], "free_level": _sysctl("kern.memorystatus_level"),
                "pressure": _sysctl("kern.memorystatus_vm_pressure_level"), "swap_used_mb": _swap_used_mb(),
                "active": len(self.procs) - len(self.paused), "paused": len(self.paused)}

    def _write_resources(self, r: dict) -> None:
        if self.resource_log is None:
            return
        self.resource_log.parent.mkdir(parents=True, exist_ok=True)
        new = not self.resource_log.exists()
        with open(self.resource_log, "a") as f:
            if new:
                f.write(",".join(r) + "\n")
            f.write(",".join("" if v is None else str(v) for v in r.values()) + "\n")

    def _handle_signal(self, signum, frame):
        self._stop = True

    # ---------------------------------------------------------------------------------------------- main loop
    def run(self) -> dict:
        caf = None
        if self.caffeinate and sys.platform == "darwin":
            caf = subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])
        old = {s: signal.signal(s, self._handle_signal) for s in (signal.SIGINT, signal.SIGTERM)}
        pending = [j for j in self.jobs if not j.done.exists()]
        for j in self.jobs:
            if j.done.exists():
                j.status = "done-before"
        last_log, last_sleep = 0.0, _last_sleep_event()  # cheap sysctl read
        try:
            while (pending or self.procs) and not self._stop:
                for name, p in list(self.procs.items()):
                    code = p.poll()
                    if code is not None:
                        job = next(j for j in self.jobs if j.name == name)
                        if name in self.paused:
                            job.paused_s += time.time() - self.paused.pop(name)
                        self._finish(job, code)
                        del self.procs[name]
                r = self._resources()
                level = r["free_level"] if r["free_level"] is not None else 100
                critical = (r["pressure"] or 0) >= 4
                active = [n for n in self.procs if n not in self.paused]
                if active and (level < self.pause_level or critical):
                    newest = max(active, key=lambda n: next(j for j in self.jobs if j.name == n).started)
                    os.killpg(self.procs[newest].pid, signal.SIGSTOP)
                    self.paused[newest] = time.time()
                    self.incidents.append({"t": time.time(), "event": "pause", "job": newest, "free_level": level,
                                           "pressure": r["pressure"]})
                    self.log(f"pause {newest} (free level {level}%, pressure {r['pressure']})")
                elif self.paused and level >= self.resume_level and not critical:
                    oldest = min(self.paused, key=self.paused.get)
                    os.killpg(self.procs[oldest].pid, signal.SIGCONT)
                    job = next(j for j in self.jobs if j.name == oldest)
                    job.paused_s += time.time() - self.paused.pop(oldest)
                    self.incidents.append({"t": time.time(), "event": "resume", "job": oldest, "free_level": level})
                    self.log(f"resume {oldest} (free level {level}%)")
                n_active = len(self.procs) - len(self.paused)
                while pending and n_active < self.max_workers and not self.paused and not critical and \
                        (level >= self.start_level or (n_active == 0 and level >= self.pause_level)):
                    job = pending.pop(0)
                    if job.done.exists():
                        job.status = "done-before"
                        continue
                    if self._take_lock(job):
                        self._start(job)
                        n_active += 1
                if time.time() - last_log >= self.log_every:
                    s = _last_sleep_event()
                    r["sleep_event"] = "" if s == last_sleep else s.replace(",", ";")
                    if s != last_sleep:
                        self.incidents.append({"t": time.time(), "event": "system_sleep", "detail": s})
                        last_sleep = s
                    self._write_resources(r)
                    last_log = time.time()
                time.sleep(self.poll_s)
        finally:
            if self._stop:
                for name, p in self.procs.items():
                    if name in self.paused:
                        os.killpg(p.pid, signal.SIGCONT)
                    os.killpg(p.pid, signal.SIGTERM)
                    job = next(j for j in self.jobs if j.name == name)
                    job.status = "interrupted"
                    if job.lock.exists():
                        job.lock.unlink()
                self.log("interrupted: running jobs terminated; rerun to resume from their last checkpoints")
            for s, h in old.items():
                signal.signal(s, h)
            if caf is not None:
                caf.terminate()
        out = {"jobs": [{"name": j.name, "status": j.status, "returncode": j.returncode,
                         "wall_s": (j.finished - j.started) if j.finished and j.started else None,
                         "paused_s": j.paused_s} for j in self.jobs],
               "incidents": self.incidents, "max_workers": self.max_workers,
               "thresholds": {"start": self.start_level, "pause": self.pause_level, "resume": self.resume_level}}
        if self.summary is not None:
            self.summary.parent.mkdir(parents=True, exist_ok=True)
            prev = json.loads(self.summary.read_text()) if self.summary.exists() else {"campaigns": []}
            prev["campaigns"].append({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **out})
            self.summary.write_text(json.dumps(prev, indent=2, default=str))
        return out
