"""Single-slot background subprocess manager for offline transcription jobs."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from whisper_timestamped.mcp_server import repo_root


def default_state_dir() -> Path:
    """Return ``%LOCALAPPDATA%\\whisper-timestamped\\mcp`` (XDG state on POSIX)."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "whisper-timestamped" / "mcp"
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "whisper-timestamped" / "mcp"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _pid_is_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except ImportError:
        pass
    except Exception:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _tail_lines(path: Path, count: int) -> List[str]:
    if not path.is_file() or count <= 0:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = text.splitlines()
    return lines[-count:]


class JobManager:
    """Queue and track one transcription subprocess at a time."""

    def __init__(
        self,
        state_dir: Optional[Path] = None,
        *,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        pid_alive_fn: Callable[[Optional[int]], bool] = _pid_is_alive,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else default_state_dir()
        self.jobs_dir = self.state_dir / "jobs"
        self._popen = popen_fn
        self._pid_alive = pid_alive_fn

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _status_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "status.json"

    def _spec_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "spec.json"

    def _log_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.log"

    def _reconcile(self, status: Dict[str, Any]) -> Dict[str, Any]:
        if status.get("status") not in ("queued", "running"):
            return status
        pid = status.get("pid")
        if pid is not None and not self._pid_alive(int(pid)):
            # Re-read once in case the worker just wrote its final status before exit.
            fresh = _read_json(self._status_path(str(status["job_id"])))
            if fresh is not None and fresh.get("status") not in ("queued", "running"):
                return fresh
            status["status"] = "failed"
            status["finished_at"] = _now_iso()
            status["error"] = status.get("error") or f"Worker process (pid {pid}) exited unexpectedly."
            _write_json_atomic(self._status_path(str(status["job_id"])), status)
        return status

    def list_jobs(self) -> List[Dict[str, Any]]:
        if not self.jobs_dir.is_dir():
            return []
        jobs: List[Dict[str, Any]] = []
        for child in self.jobs_dir.iterdir():
            if not child.is_dir():
                continue
            status = _read_json(child / "status.json")
            if status is None or "job_id" not in status:
                continue
            jobs.append(self._reconcile(status))
        jobs.sort(key=lambda j: str(j.get("created_at") or ""), reverse=True)
        return jobs

    def active_job(self) -> Optional[Dict[str, Any]]:
        for job in self.list_jobs():
            if job.get("status") in ("queued", "running"):
                return job
        return None

    def enqueue(
        self,
        items: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
        *,
        version_policy: str = "skip_if_exists",
        promote_hash: Optional[str] = None,
        low_priority: bool = True,
    ) -> Dict[str, Any]:
        """Start a detached transcription subprocess if no other job is active."""
        if not items:
            raise ValueError("No recordings to transcribe.")
        running = self.active_job()
        if running is not None:
            raise RuntimeError(
                f"Job {running['job_id']} is already {running['status']} (pid {running.get('pid')}). "
                "Wait for it to finish or cancel it first."
            )

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"{stamp}_{uuid.uuid4().hex[:6]}"
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        spec_path = self._spec_path(job_id)
        status_path = self._status_path(job_id)
        log_path = self._log_path(job_id)

        spec = {
            "job_id": job_id,
            "created_at": _now_iso(),
            "status_path": str(status_path),
            "log_path": str(log_path),
            "params": dict(params),
            "version_policy": str(version_policy),
            "promote_hash": promote_hash,
            "low_priority": bool(low_priority),
            "items": [dict(it) for it in items],
        }
        status = {
            "job_id": job_id,
            "status": "queued",
            "created_at": spec["created_at"],
            "started_at": None,
            "finished_at": None,
            "pid": None,
            "backend": params.get("backend"),
            "model_name": params.get("model_name"),
            "mode": params.get("crisper_mode"),
            "version_policy": spec["version_policy"],
            "total": len(items),
            "done": [],
            "skipped": [],
            "failed": [],
            "current_file": None,
            "error": None,
            "log_path": str(log_path),
        }
        _write_json_atomic(spec_path, spec)
        _write_json_atomic(status_path, status)

        cmd = [sys.executable, "-m", "whisper_timestamped.mcp_server.transcribe_job", str(spec_path)]
        popen_kwargs: Dict[str, Any] = {
            "cwd": str(repo_root()),
            "stdin": subprocess.DEVNULL,
            "close_fds": True,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        with open(log_path, "ab") as log_file:
            popen_kwargs["stdout"] = log_file
            popen_kwargs["stderr"] = subprocess.STDOUT
            proc = self._popen(cmd, **popen_kwargs)

        status["pid"] = getattr(proc, "pid", None)
        _write_json_atomic(status_path, status)
        return status

    def get_status(
        self,
        job_id: Optional[str] = None,
        *,
        log_lines: int = 40,
    ) -> Optional[Dict[str, Any]]:
        """Return status and log tail for *job_id*, or the most recent job if omitted."""
        if job_id and str(job_id).strip():
            status = _read_json(self._status_path(str(job_id).strip()))
            if status is None:
                return None
            status = self._reconcile(status)
        else:
            jobs = self.list_jobs()
            if not jobs:
                return None
            status = jobs[0]
        result = dict(status)
        result["log_tail"] = _tail_lines(self._log_path(str(status["job_id"])), int(log_lines))
        return result

    def cancel(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        """Terminate an active transcription subprocess and record it as cancelled."""
        target = self.get_status(job_id, log_lines=0) if (job_id and job_id.strip()) else self.active_job()
        if target is None:
            raise ValueError("No matching active transcription job to cancel.")
        if target.get("status") not in ("queued", "running"):
            return target

        pid = target.get("pid")
        if pid is not None and self._pid_alive(int(pid)):
            terminated = False
            try:
                import psutil

                proc = psutil.Process(int(pid))
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except psutil.TimeoutExpired:
                    proc.kill()
                terminated = True
            except ImportError:
                pass
            except Exception:
                terminated = True

            if not terminated:
                try:
                    os.kill(int(pid), signal.SIGTERM)
                except OSError:
                    pass

        target["status"] = "cancelled"
        target["finished_at"] = _now_iso()
        target["current_file"] = None
        target.pop("log_tail", None)
        _write_json_atomic(self._status_path(str(target["job_id"])), target)
        return target
