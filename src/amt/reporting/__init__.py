"""Automatic HTML run reports: ordered event log, visual evidence, charts and a self-contained page."""
from .events import Badge, BarChart, HeatTable, Image, LineChart, Section, Series, Table
from .session import LoggedLLM, RunSession

__all__ = [
    "Badge", "BarChart", "HeatTable", "Image", "LineChart", "LoggedLLM", "RunSession", "Section", "Series", "Table",
]
