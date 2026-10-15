"""A run session: collects events in order, captures warnings and errors, writes the report at the end.

    with RunSession(out_dir, "My run") as run:
        run.phase("Generation", "Qwen proposes new MRs")
        run.info("Loaded 8 MRs", facts={"count": 8})
        run.warn("Ollama is slow")

The report (report.html) and the machine-readable log (events.jsonl) are written when the block
exits, also when it exits because of an exception, so a crashed run still leaves a readable trail.
"""
from __future__ import annotations

import json
import logging
import time
import traceback
import warnings
from pathlib import Path
from typing import Callable

from .events import EventLog, Section

_CAPTURED_LOGGERS = ("", "ultralytics", "sentence_transformers", "transformers", "urllib3", "httpx")


class _LogHandler(logging.Handler):
    def __init__(self, session: "RunSession", level: int = logging.WARNING):
        super().__init__(level)
        self.session = session

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - a broken log record must not break the run
            msg = str(record.msg)
        level = "error" if record.levelno >= logging.ERROR else "warning"
        self.session.add(level, f"Log message from {record.name}", msg, kind_hint="captured")


class RunSession:
    def __init__(self, out_dir: str | Path, title: str, subtitle: str = "", meta: dict | None = None, clock: Callable[[], float] = time.perf_counter):
        self.out_dir = Path(out_dir)
        self.title, self.subtitle = title, subtitle
        self.meta: dict = dict(meta or {})
        self.log = EventLog(clock)
        self.sections: list[Section] = []
        self.summary: dict = {}  # headline numbers shown as tiles at the top of the report
        self.current_phase = "Setup"
        self.current_group = ""
        self.report_path: Path | None = None
        self._handler: _LogHandler | None = None
        self._old_showwarning = None
        self._captured: list[logging.Logger] = []

    # ---- logging API ----
    def add(self, level: str, title: str, text: str = "", kind_hint: str = "", **extra):
        if kind_hint == "captured":
            extra.setdefault("facts", {})["source"] = "captured automatically"
        return self.log.add(level, self.current_phase, self.current_group, title, text, **extra)

    def info(self, title: str, text: str = "", **extra):
        return self.add("info", title, text, **extra)

    def success(self, title: str, text: str = "", **extra):
        return self.add("success", title, text, **extra)

    def warn(self, title: str, text: str = "", **extra):
        return self.add("warning", title, text, **extra)

    def error(self, title: str, text: str = "", **extra):
        return self.add("error", title, text, **extra)

    def phase(self, name: str, text: str = "") -> None:
        """Start a new stage; it becomes a heading in the timeline and an entry in the navigation."""
        self.current_phase, self.current_group = name, ""
        self.log.add("info", name, "", name, text, kind="phase")

    def group(self, name: str = "") -> None:
        """Visually group the next events (for example one selection step)."""
        self.current_group = name

    def section(self, section: Section) -> None:
        self.sections.append(section)

    # ---- capture ----
    def __enter__(self) -> "RunSession":
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._handler = _LogHandler(self)
        for name in _CAPTURED_LOGGERS:
            lg = logging.getLogger(name)
            if name and lg.propagate:
                continue  # its records already reach the root handler; attaching twice would log each one twice
            self._captured.append(lg)
            lg.addHandler(self._handler)
        self._old_showwarning = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):  # noqa: ANN001
            self.warn(f"Python warning: {category.__name__}", str(message), facts={"where": f"{Path(filename).name}:{lineno}"})

        warnings.showwarning = show
        self.log.add("info", self.current_phase, "", "Run started", self.subtitle, kind="event", facts=dict(self.meta))
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self.error(
                f"The run stopped with {exc_type.__name__}", str(exc),
                blocks=[("Traceback", "".join(traceback.format_exception(exc_type, exc, tb)))],
            )
        else:
            self.log.add("success", self.current_phase, "", "Run finished", f"Total time {self.log.elapsed:.1f} s")
        warnings.showwarning = self._old_showwarning
        for lg in self._captured:
            lg.removeHandler(self._handler)
        self._captured.clear()
        self.finish()
        return False  # never swallow the exception

    def finish(self) -> Path:
        from .render import render_report  # local import: render depends on this module's data classes

        self.out_dir.mkdir(parents=True, exist_ok=True)
        lines = (json.dumps(e.to_json()) for e in self.log.events)
        (self.out_dir / "events.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.report_path = self.out_dir / "report.html"
        self.report_path.write_text(render_report(self), encoding="utf-8")
        return self.report_path

    @property
    def status(self) -> str:
        if self.log.count("error"):
            return "finished with errors"
        if self.log.count("warning"):
            return "finished with warnings"
        return "finished cleanly"


_PURPOSES = (
    ("You choose the next metamorphic relation", "Qwen picks the next MR from the bandit's shortlist"),
    ("This metamorphic relation failed validation", "Qwen repairs an MR that failed validation"),
)


def describe_llm_call(messages: list[dict]) -> str:
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    for marker, purpose in _PURPOSES:
        if system.startswith(marker) or user.startswith(marker):
            return purpose
    return "Qwen proposes new MRs"


class LoggedLLM:
    """Wraps an LLM client so that every call is written to the run log, with prompt, reply and timing.

    verbose=False keeps only counts and failures, for stages that make hundreds of calls.
    """

    def __init__(self, client, session: RunSession, verbose: bool = True):
        self.client, self.session, self.verbose = client, session, verbose
        self.calls = 0
        self.failures = 0
        self.seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.client, name)

    def chat(self, messages, json_mode=False, temperature=None, seed=None):
        self.calls += 1
        n, purpose = self.calls, describe_llm_call(messages)
        started = time.perf_counter()
        try:
            reply = self.client.chat(messages, json_mode=json_mode, temperature=temperature, seed=seed)
        except Exception as e:  # noqa: BLE001 - logged, then re-raised unchanged
            self.failures += 1
            self.seconds += time.perf_counter() - started
            self.session.error(
                f"Qwen call #{n} failed: {purpose}", f"{type(e).__name__}: {e}",
                facts={"model": getattr(self.client, "model", "?"), "seed": seed},
                duration=time.perf_counter() - started,
            )
            raise
        took = time.perf_counter() - started
        self.seconds += took
        if self.verbose:
            self.session.info(
                f"Qwen call #{n}: {purpose}",
                facts={"model": getattr(self.client, "model", "?"), "temperature": temperature if temperature is not None else getattr(self.client, "temperature", "default"), "seed": seed,
                       "json mode": json_mode, "reply length": f"{len(reply)} characters"},
                blocks=[(m["role"].capitalize() + " prompt", m["content"]) for m in messages] + [("Qwen's reply", reply)],
                duration=took,
            )
        return reply
