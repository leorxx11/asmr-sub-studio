"""Background task manager with FIFO sequential queue and real-time SSE streaming."""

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
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str = ""
    stage_index: int = 0
    stage_total: int = 0
    detail: str = ""
    percent: float = 0.0
    done: int = 0
    total: int = 0
    eta_s: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str = ""
    outputs: list[str] = field(default_factory=list)
    output_dir: str = ""
    usage_stats: dict[str, int] = field(default_factory=dict)
    logs: list[dict[str, Any]] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _subscribers: list[queue.Queue] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self, queue_position: int = 0) -> dict[str, Any]:
        with self._lock:
            if self.started_at is not None:
                elapsed = (self.finished_at or time.time()) - self.started_at
            else:
                elapsed = 0.0
            return {
                "task_id": self.task_id,
                "kind": self.kind,
                "title": self.title,
                "status": self.status,
                "queue_position": queue_position,
                "stage": self.stage,
                "stage_index": self.stage_index,
                "stage_total": self.stage_total,
                "detail": self.detail,
                "percent": round(self.percent, 1),
                "done": self.done,
                "total": self.total,
                "eta_s": round(self.eta_s, 1),
                "elapsed_s": round(max(0.0, elapsed), 1),
                "created_at": self.created_at,
                "error": self.error,
                "outputs": list(self.outputs),
                "output_dir": self.output_dir,
                "usage_stats": dict(self.usage_stats),
                "logs": list(self.logs[-300:]),
            }

    def _elapsed_unlocked(self) -> float:
        if self.started_at is None:
            return 0.0
        return round(max(0.0, (self.finished_at or time.time()) - self.started_at), 1)

    def set_stage(self, stage: str, stage_index: int = 0, stage_total: int = 0, detail: str = "") -> None:
        with self._lock:
            self.stage = stage
            self.stage_index = stage_index
            self.stage_total = stage_total
            if detail:
                self.detail = detail
            elapsed = self._elapsed_unlocked()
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
                "elapsed_s": elapsed,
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

    def add_log(self, message: str, level: str = "info", channel: str = "") -> None:
        entry: dict[str, Any] = {"ts": time.strftime("%H:%M:%S"), "level": level, "message": message}
        if channel:
            entry["channel"] = channel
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
            elapsed = self._elapsed_unlocked()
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
                "elapsed_s": elapsed,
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
    """Single-worker FIFO task manager preventing GPU VRAM collisions on batch jobs."""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskRecord] = {}
        self._pending_order: list[str] = []
        self._work_q: queue.Queue[tuple[TaskRecord, Callable[[TaskRecord], dict[str, Any] | None]]] = (
            queue.Queue()
        )
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="asmr-task-worker")
        self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            rec, target = self._work_q.get()
            try:
                with self._lock:
                    if rec.task_id in self._pending_order:
                        self._pending_order.remove(rec.task_id)
                with rec._lock:
                    if rec.stop_event.is_set() or rec.status == "cancelled":
                        if rec.status != "cancelled":
                            rec.status = "cancelled"
                            rec.finished_at = time.time()
                        continue
                    rec.status = "running"
                    rec.started_at = time.time()
                    if rec.detail == "排队等待执行...":
                        rec.detail = ""
                rec.emit("snapshot", rec.snapshot())
                self._execute_one(rec, target)
            finally:
                self._work_q.task_done()

    @staticmethod
    def _execute_one(
        rec: TaskRecord,
        target: Callable[[TaskRecord], dict[str, Any] | None],
    ) -> None:
        try:
            result = target(rec) or {}
            with rec._lock:
                if rec.stop_event.is_set():
                    rec.status = "cancelled"
                else:
                    rec.status = "completed"
                    rec.percent = 100.0
                    rec.detail = "已完成"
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

    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            return self._tasks.get(task_id)

    def queue_position(self, task_id: str) -> int:
        with self._lock:
            try:
                return self._pending_order.index(task_id) + 1
            except ValueError:
                return 0

    def list_recent(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            all_tasks = list(self._tasks.values())
            pending_pos = {tid: idx + 1 for idx, tid in enumerate(self._pending_order)}

        running = [t for t in all_tasks if t.status == "running"]
        queued = sorted(
            (t for t in all_tasks if t.status == "queued"),
            key=lambda t: pending_pos.get(t.task_id, 9999),
        )
        finished = sorted(
            (t for t in all_tasks if t.status not in ("running", "queued")),
            key=lambda t: t.created_at,
            reverse=True,
        )
        ordered = running + queued + finished
        return [t.snapshot(queue_position=pending_pos.get(t.task_id, 0)) for t in ordered[:limit]]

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
        rec = TaskRecord(task_id=tid, kind=kind, title=title, status="queued", detail="排队等待执行...")
        with self._lock:
            self._tasks[tid] = rec
            self._pending_order.append(tid)
            if len(self._tasks) > 100:
                oldest = sorted(self._tasks.values(), key=lambda x: x.created_at)[:20]
                for old in oldest:
                    if old.status not in ("running", "queued"):
                        self._tasks.pop(old.task_id, None)
        self._work_q.put((rec, target))
        return rec

    def cancel(self, task_id: str) -> bool:
        rec = self.get(task_id)
        if not rec:
            return False
        with rec._lock:
            if rec.status == "queued":
                rec.stop_event.set()
                rec.status = "cancelled"
                rec.detail = "已取消排队"
                rec.finished_at = time.time()
                cancelled_from_queue = True
            elif rec.status == "running":
                rec.stop_event.set()
                cancelled_from_queue = False
            else:
                return False

        if cancelled_from_queue:
            with self._lock:
                if task_id in self._pending_order:
                    self._pending_order.remove(task_id)
            rec.add_log("已取消排队", "warn")
            rec.emit("done", rec.snapshot())
        else:
            rec.add_log("正在停止任务...", "warn")
        return True

    def cancel_queued(self) -> int:
        with self._lock:
            pending_ids = list(self._pending_order)
        count = 0
        for tid in pending_ids:
            if self.cancel(tid):
                count += 1
        return count

    def cancel_all(self) -> None:
        self.cancel_queued()
        with self._lock:
            for t in self._tasks.values():
                if t.status == "running":
                    t.stop_event.set()
