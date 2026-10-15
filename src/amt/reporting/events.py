"""Data model for a run report: an ordered list of events plus result sections.

Every event gets a sequence number and a timestamp when it is added, under a lock, so the order in
the report is exactly the order in which things happened.
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

LEVELS = ("info", "success", "warning", "error")


@dataclass
class Badge:
    """A small coloured label inside a table cell (kind: good, bad, warn, neutral)."""
    text: str
    kind: str = "neutral"

    def __str__(self) -> str:
        return self.text


@dataclass
class Table:
    columns: list[str]
    rows: list[list[Any]]
    title: str = ""
    note: str = ""


@dataclass
class Image:
    caption: str
    uri: str  # data: URI, so the report is one self-contained file
    note: str = ""


@dataclass
class Event:
    seq: int
    t: float  # seconds since the run started
    ts: str  # wall-clock time, ISO 8601
    level: str
    phase: str
    group: str
    title: str
    text: str = ""
    kind: str = "event"  # "event" or "phase" (a section heading in the timeline)
    facts: dict[str, Any] = field(default_factory=dict)
    tables: list[Table] = field(default_factory=list)
    images: list[Image] = field(default_factory=list)
    blocks: list[tuple[str, str]] = field(default_factory=list)  # (label, text) shown in collapsible boxes
    duration: float | None = None

    def to_json(self) -> dict:
        """Machine-readable form for events.jsonl; images are reduced to captions and sizes."""
        return {
            "seq": self.seq, "t": round(self.t, 3), "ts": self.ts, "level": self.level, "kind": self.kind,
            "phase": self.phase, "group": self.group, "title": self.title, "text": self.text,
            "facts": {k: _plain(v) for k, v in self.facts.items()},
            "tables": [{"title": t.title, "columns": t.columns, "rows": [[_plain(c) for c in r] for r in t.rows]} for t in self.tables],
            "images": [{"caption": i.caption, "bytes": len(i.uri)} for i in self.images],
            "blocks": [{"label": label, "text": text} for label, text in self.blocks],
            "duration": None if self.duration is None else round(self.duration, 3),
        }


def _plain(v: Any) -> Any:
    if isinstance(v, Badge):
        return v.text
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return str(v)


class EventLog:
    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self._t0 = clock()
        self._lock = threading.Lock()
        self.events: list[Event] = []
        self.started_at = dt.datetime.now().astimezone()

    def add(self, level: str, phase: str, group: str, title: str, text: str = "", kind: str = "event", **extra) -> Event:
        if level not in LEVELS:
            raise ValueError(f"unknown level '{level}'")
        with self._lock:
            now = self._clock() - self._t0
            ev = Event(
                seq=len(self.events) + 1, t=now,
                ts=(self.started_at + dt.timedelta(seconds=now)).isoformat(timespec="milliseconds"),
                level=level, phase=phase, group=group, title=title, text=text, kind=kind, **extra,
            )
            self.events.append(ev)
            return ev

    def count(self, level: str) -> int:
        return sum(1 for e in self.events if e.level == level and e.kind == "event")

    @property
    def elapsed(self) -> float:
        return self._clock() - self._t0


# ---- result sections and charts (rendered after the timeline) ----

@dataclass
class Series:
    name: str
    xs: list[float]
    ys: list[float]
    slot: int = 0  # categorical colour slot, assigned in a fixed order and never cycled


@dataclass
class LineChart:
    title: str
    series: list[Series]
    x_label: str = ""
    y_label: str = ""
    note: str = ""
    decimals: int = 2


@dataclass
class BarChart:
    title: str
    labels: list[str]
    values: list[float]
    note: str = ""
    decimals: int = 2
    max_value: float | None = None


@dataclass
class HeatTable:
    title: str
    row_labels: list[str]
    col_labels: list[str]
    values: list[list[float | None]]
    note: str = ""
    decimals: int = 2


@dataclass
class Section:
    title: str
    text: str = ""
    facts: dict[str, Any] = field(default_factory=dict)
    tables: list[Table] = field(default_factory=list)
    charts: list[Any] = field(default_factory=list)
    images: list[Image] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
