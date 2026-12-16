"""Background task manager with real-time Server-Sent Events (SSE) log & progress streaming."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskRecord:
    task_id: str
    kind: str
    title: str
    status: str = "running"  # running | completed | failed | cancelled
    stage: str = ""
    stage_index: int = 0
    stage_total: int = 0
    detail: str = ""
    percent: float = 0.0
    done: int = 0
    total: int = 0
    eta_s: float = 0.0
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str = ""
    outputs: list[str] = field(default_factory=list)
    output_dir: str = ""
    usage_stats: dict[str, int] = field(default_factory=dict)
    logs: list[dict[str, Any]] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _subscribers: list[queue.Queue] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed = (self.finished_at or time.time()) - self.created_at
            return {
                "task_id": self.task_id,
                "kind": self.kind,
                "title": self.title,
                "status": self.status,
                "stage": self.stage,
                "stage_index": self.stage_index,
                "stage_total": self.stage_total,
                "detail": self.detail,
                "percent": round(self.percent, 1),
                "done": self.done,
                "total": self.total,
                "eta_s": round(self.eta_s, 1),
                "elapsed_s": round(elapsed, 1),
                "created_at": self.created_at,
                "error": self.error,
                "outputs": list(self.outputs),
                "output_dir": self.output_dir,
                "usage_stats": dict(self.usage_stats),
                "logs": list(self.logs[-300:]),
            }

    def set_stage(self, stage: str, stage_index: int = 0, stage_total: int = 0, detail: str = "") -> None:
        with self._lock:
            self.stage = stage
            self.stage_index = stage_index
            self.stage_total = stage_total
            if detail:
                self.detail = detail
        self.emit(
            "progress",
            {
                "stage": stage,
                "stage_index": stage_index,
                "stage_total": stage_total,
                "detail": self.detail,
                "done": self.done,
                "total": self.total,
                "percent": round(self.percent, 1),
                "eta_s": round(self.eta_s, 1),
                "usage_stats": dict(self.usage_stats),
            },
        )

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        with self._lock:
            for q in list(self._subscribers):
                try:
                    q.put_nowait({"event": event_type, "data": data})
                except queue.Full:
                    pass

    def add_log(self, message: str, level: str = "info") -> None:
        entry = {"ts": time.strftime("%H:%M:%S"), "level": level, "message": message}
        with self._lock:
            self.logs.append(entry)
            if len(self.logs) > 1000:
                self.logs = self.logs[-600:]
        self.emit("log", entry)

    def set_progress(
        self,
        done: int,
        total: int,
        eta_s: float = 0.0,
        usage_stats: dict[str, int] | None = None,
        detail: str | None = None,
        percent: float | None = None,
    ) -> None:
        pct = percent if percent is not None else ((done * 100.0 / total) if total > 0 else 0.0)
        with self._lock:
            self.done = done
            self.total = total
            self.percent = min(100.0, max(0.0, pct))
            self.eta_s = max(0.0, eta_s)
            if detail is not None:
                self.detail = detail
            if usage_stats:
                self.usage_stats = dict(usage_stats)
        self.emit(
            "progress",
            {
                "stage": self.stage,
                "stage_index": self.stage_index,
                "stage_total": self.stage_total,
                "detail": self.detail,
                "done": done,
                "total": total,
                "percent": round(self.percent, 1),
                "eta_s": round(self.eta_s, 1),
                "usage_stats": dict(self.usage_stats),
            },
        )

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)


class TaskManager:
    def __init__(self) -> None:
        self._tasks: dict[str, TaskRecord] = {}
        self._lock = threading.Lock()

    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list_recent(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)
            return [t.snapshot() for t in ordered[:limit]]

    def has_running(self, kind: str | None = None) -> bool:
        with self._lock:
            for t in self._tasks.values():
                if t.status == "running" and (kind is None or t.kind == kind):
                    return True
            return False

    def start(
        self,
        kind: str,
        title: str,
        target: Callable[[TaskRecord], dict[str, Any] | None],
    ) -> TaskRecord:
        tid = uuid.uuid4().hex[:10]
        rec = TaskRecord(task_id=tid, kind=kind, title=title)
        with self._lock:
            self._tasks[tid] = rec
            if len(self._tasks) > 50:
                oldest = sorted(self._tasks.values(), key=lambda x: x.created_at)[:10]
                for old in oldest:
                    if old.status != "running":
                        self._tasks.pop(old.task_id, None)

        def _runner():
            try:
                result = target(rec) or {}
                with rec._lock:
                    if rec.stop_event.is_set():
                        rec.status = "cancelled"
                    else:
                        rec.status = "completed"
                        rec.percent = 100.0
                    if "outputs" in result:
                        rec.outputs = [str(x) for x in result["outputs"]]
                    if "output_dir" in result:
                        rec.output_dir = str(result["output_dir"])
                    if "usage_stats" in result and result["usage_stats"]:
                        rec.usage_stats = dict(result["usage_stats"])
                    rec.finished_at = time.time()
            except InterruptedError as exc:
                with rec._lock:
                    rec.status = "cancelled"
                    rec.error = str(exc)
                    rec.finished_at = time.time()
                rec.add_log(f"任务已取消：{exc}", "warn")
            except Exception as exc:
                with rec._lock:
                    rec.status = "failed"
                    rec.error = str(exc)
                    rec.finished_at = time.time()
                rec.add_log(f"任务执行失败：{exc}", "err")
            finally:
                rec.emit("done", rec.snapshot())

        threading.Thread(target=_runner, daemon=True).start()
        return rec

    def cancel(self, task_id: str) -> bool:
        rec = self.get(task_id)
        if not rec or rec.status != "running":
            return False
        rec.stop_event.set()
        rec.add_log("正在停止任务...", "warn")
        return True

    def cancel_all(self) -> None:
        with self._lock:
            for t in self._tasks.values():
                if t.status == "running":
                    t.stop_event.set()
