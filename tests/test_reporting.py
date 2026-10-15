import json
import logging
import warnings

import cv2
import numpy as np
import pytest

from amt.core.schemas import Detection, GroundTruthBox
from amt.generation.llm_client import LLMError
from amt.knowledge.loaders import load_mr_knowledge_base
from amt.reporting import Badge, BarChart, HeatTable, Image, LineChart, LoggedLLM, RunSession, Section, Series, Table
from amt.reporting.charts import nice_ticks, render_chart
from amt.reporting.visuals import (
    RecordingDetector, detection_images, draw_boxes, execution_images, to_data_uri, trace_execution,
)

KB = {m.mr_id: m for m in load_mr_knowledge_base()}


# ---- event order, levels, capture ----

def test_events_are_numbered_in_the_order_they_are_added(tmp_path):
    with RunSession(tmp_path, "t") as run:
        run.phase("Stage one", "why we do this")
        run.info("first")
        run.warn("second")
        run.error("third")
    seqs = [e.seq for e in run.log.events]
    assert seqs == list(range(1, len(seqs) + 1))
    titles = [e.title for e in run.log.events]
    assert titles.index("first") < titles.index("second") < titles.index("third")
    times = [e.t for e in run.log.events]
    assert times == sorted(times)


def test_python_warnings_and_log_messages_become_events_in_order(tmp_path):
    with RunSession(tmp_path, "t") as run:
        run.info("before")
        warnings.warn("something odd", UserWarning)
        logging.getLogger("some.library").warning("library says careful")
        logging.getLogger("some.library").error("library says broken")
        run.info("after")
    ev = [(e.level, e.title) for e in run.log.events if e.kind == "event"]
    flat = [t for _, t in ev]
    i, j, k, m = (flat.index("before"), next(n for n, t in enumerate(flat) if "UserWarning" in t),
                  next(n for n, t in enumerate(flat) if "some.library" in t), flat.index("after"))
    assert i < j < k < m
    assert ("warning", "Python warning: UserWarning") in ev
    assert any(lv == "error" and "some.library" in t for lv, t in ev)


def test_handlers_and_warning_hook_are_restored_afterwards(tmp_path):
    before = warnings.showwarning
    handlers = list(logging.getLogger().handlers)
    with RunSession(tmp_path, "t"):
        pass
    assert warnings.showwarning is before and logging.getLogger().handlers == handlers


def test_an_exception_is_logged_and_the_report_is_still_written(tmp_path):
    with pytest.raises(ValueError):
        with RunSession(tmp_path, "crashy") as run:
            run.info("working")
            raise ValueError("boom")
    assert (tmp_path / "report.html").exists() and (tmp_path / "events.jsonl").exists()
    last = run.log.events[-1]
    assert last.level == "error" and "ValueError" in last.title and "boom" in last.text and "Traceback" in last.blocks[0][0]
    assert run.status == "finished with errors"
    assert "boom" in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_status_reflects_the_worst_level(tmp_path):
    with RunSession(tmp_path / "a", "t") as clean:
        clean.info("x")
    with RunSession(tmp_path / "b", "t") as warned:
        warned.warn("x")
    assert clean.status == "finished cleanly" and warned.status == "finished with warnings"


def test_events_jsonl_is_one_json_object_per_line_without_image_bytes(tmp_path):
    img = Image("cap", to_data_uri(np.zeros((20, 20, 3), np.uint8)))
    with RunSession(tmp_path, "t") as run:
        run.info("with picture", images=[img], facts={"k": Badge("ok", "good")}, tables=[Table(["a"], [[1]])])
    lines = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    pic = next(e for e in lines if e["title"] == "with picture")
    assert pic["images"][0]["caption"] == "cap" and "uri" not in pic["images"][0] and pic["facts"]["k"] == "ok"
    assert [e["seq"] for e in lines] == sorted(e["seq"] for e in lines)


# ---- logged LLM ----

class Stub:
    model = "stub-model"

    def __init__(self, reply="{}", error=None):
        self.reply, self.error = reply, error

    def chat(self, messages, json_mode=False, temperature=None, seed=None):
        if self.error:
            raise self.error
        return self.reply


def test_llm_calls_are_logged_with_prompt_reply_and_purpose(tmp_path):
    with RunSession(tmp_path, "t") as run:
        llm = LoggedLLM(Stub('{"mr_id": "x"}'), run)
        out = llm.chat([{"role": "system", "content": "You choose the next metamorphic relation (MR)"}, {"role": "user", "content": "Image: dark"}], json_mode=True, seed=3)
        fix = llm.chat([{"role": "user", "content": "This metamorphic relation failed validation.\n\nProblems: x"}])
    assert out == '{"mr_id": "x"}' and llm.calls == 2 and llm.model == "stub-model"
    calls = [e for e in run.log.events if e.title.startswith("Qwen call")]
    assert "picks the next MR" in calls[0].title and "repairs" in calls[1].title
    assert ("Qwen's reply", '{"mr_id": "x"}') in calls[0].blocks and calls[0].facts["seed"] == 3 and calls[0].duration is not None


def test_llm_failures_are_logged_as_errors_and_reraised(tmp_path):
    with RunSession(tmp_path, "t") as run:
        llm = LoggedLLM(Stub(error=LLMError("server down")), run)
        with pytest.raises(LLMError):
            llm.chat([{"role": "user", "content": "hi"}])
    err = next(e for e in run.log.events if e.level == "error")
    assert "failed" in err.title and "server down" in err.text and llm.failures == 1


def test_quiet_mode_logs_only_failures(tmp_path):
    with RunSession(tmp_path, "t") as run:
        llm = LoggedLLM(Stub("ok"), run, verbose=False)
        for _ in range(5):
            llm.chat([{"role": "user", "content": "hi"}])
    assert llm.calls == 5 and not [e for e in run.log.events if e.title.startswith("Qwen call")]


# ---- charts ----

def test_nice_ticks_cover_the_range_with_round_steps():
    t = nice_ticks(0, 87)
    assert t[0] == 0 and t[-1] >= 87 and len({round(b - a, 6) for a, b in zip(t, t[1:])}) == 1


def test_line_chart_has_legend_table_view_and_labels_escaped():
    chart = LineChart("Regret <b>", [Series("Bandit", [0, 1, 2], [0, 1, 3], 0), Series("Random", [0, 1, 2], [0, 2, 6], 1)], "step", "regret")
    out = render_chart(chart, "c1")
    assert out.count('class="legend"') == 1 and "Table view" in out and "&lt;b&gt;" in out and "<b>" not in out.split("<h4>")[1].split("</h4>")[0]
    assert 'class="line s1"' in out and 'class="line s2"' in out and "data-chart" in out


def test_single_series_has_no_legend_and_empty_chart_is_safe():
    one = render_chart(LineChart("One", [Series("Only", [0, 1], [1, 2])]), "c")
    assert 'class="legend"' not in one
    assert "No data" in render_chart(LineChart("Empty", []), "c") and "No data" in render_chart(BarChart("Empty", [], []), "c")


def test_bar_and_heat_charts_render_values_and_missing_cells():
    bars = render_chart(BarChart("Bars", ["MR-A", "MR-B"], [0.5, 0.25]), "b")
    assert "MR-A" in bars and "0.50" in bars and bars.count('class="bar s1"') == 2
    heat = render_chart(HeatTable("Heat", ["ctx1"], ["MR-A", "MR-B"], [[0.8, None]]), "h")
    assert "0.80" in heat and "–" in heat and "color-mix" in heat


# ---- pictures ----

def test_data_uri_is_a_decodable_jpeg_and_is_downscaled():
    uri = to_data_uri(np.full((800, 1600, 3), 90, np.uint8), max_width=400)
    assert uri.startswith("data:image/jpeg;base64,")
    import base64
    img = cv2.imdecode(np.frombuffer(base64.b64decode(uri.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (200, 400)


def test_draw_boxes_leaves_the_input_untouched():
    img = np.zeros((50, 50, 3), np.uint8)
    out = draw_boxes(img, [(5, 5, 40, 40)], (0, 255, 0))
    assert img.sum() == 0 and out.sum() > 0


class FlipAwareDetector:
    """Finds two cars in the source; after the change it finds neither where the flip puts them."""

    def __init__(self):
        self.n = 0

    def predict(self, image):
        self.n += 1
        if self.n == 1:
            return [Detection(box=(10, 20, 50, 60), cls=4), Detection(box=(100, 40, 140, 80), cls=4)]
        return [Detection(box=(30, 20, 70, 60), cls=4), Detection(box=(5, 5, 20, 20), cls=1)]


def test_trace_matches_the_executor_verdict_and_classifies_boxes():
    img = np.full((120, 200, 3), 100, np.uint8)
    mr = KB["MR-PRE-003"]  # horizontal flip: x -> 200 - x
    trace = trace_execution(mr, img, FlipAwareDetector(), image_id="i1")
    # mapped source boxes: (150,20,190,60) and (60,40,100,80); follow-up has (30,20,70,60) and a pedestrian: nothing agrees
    assert trace.result.n_source == 2 and trace.result.n_followup == 2
    assert trace.matched == [] and len(trace.missed) == 2 and len(trace.extra) == 2
    assert len(trace.matched) == trace.result.evidence["tp"]
    assert len(trace.missed) == trace.result.evidence["fn"] and len(trace.extra) == trace.result.evidence["fp"]
    imgs = execution_images(trace, img, [GroundTruthBox(box=(10, 20, 50, 60), cls=4)])
    assert [i.caption.split(":")[0] for i in imgs] == ["Original photo", "Changed photo", "What is really there"]
    assert all(i.uri.startswith("data:image/jpeg") for i in imgs)


def test_trace_with_no_detections_is_not_an_error():
    class Nothing:
        def predict(self, image):
            return []

    trace = trace_execution(KB["MR-PRE-002"], np.full((60, 80, 3), 90, np.uint8), Nothing())
    assert trace.result.applicable is False and trace.matched == [] and trace.missed == [] and trace.extra == []
    assert len(execution_images(trace, np.zeros((60, 80, 3), np.uint8))) == 2


def test_recording_detector_keeps_both_calls_in_order():
    rec = RecordingDetector(FlipAwareDetector())
    rec.predict(np.zeros((10, 10, 3), np.uint8))
    rec.predict(np.ones((10, 10, 3), np.uint8))
    assert len(rec.calls) == 2 and rec.calls[0].image.sum() == 0 and rec.calls[1].image.sum() > 0


def test_detection_images_with_and_without_ground_truth():
    img = np.zeros((40, 40, 3), np.uint8)
    assert len(detection_images(img, [Detection(box=(1, 1, 9, 9), cls=4)])) == 1
    assert len(detection_images(img, [], [GroundTruthBox(box=(1, 1, 9, 9), cls=4)])) == 2


# ---- the page ----

def test_report_contains_everything_in_order_and_is_self_contained(tmp_path):
    img = Image("Original photo", to_data_uri(np.full((30, 30, 3), 200, np.uint8)), "note")
    with RunSession(tmp_path, "Demo run", "a subtitle", meta={"seed": 7}) as run:
        run.summary = {"Accepted": 5, "Mean reward": (0.64, "simulated")}
        run.phase("Generation", "Qwen proposes MRs")
        run.group("Step 1")
        run.info("Asked Qwen", "because we need MRs", facts={"n": 3}, tables=[Table(["a", "b"], [[1, Badge("ok", "good")]])], images=[img],
                 blocks=[("Prompt", "hello <script>alert(1)</script>")])
        run.warn("Slow", "took long")
        run.section(Section("Findings", "text", bullets=["one"], charts=[LineChart("c", [Series("s", [0, 1], [1, 2])])], tables=[Table(["x"], [[1]])]))
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert page.index("Asked Qwen") < page.index("Slow") < page.index("Findings")
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "data:image/jpeg;base64," in page and "Demo run" in page and "Mean reward" in page and "finished with warnings" in page
    assert "http://" not in page.replace("http://www.w3.org", "") and "https://" not in page  # nothing is loaded from outside
    assert page.count('id="e') >= 4 and 'data-level="warning"' in page and "Step 1" in page


def test_every_event_id_in_the_navigation_exists_in_the_page(tmp_path):
    with RunSession(tmp_path, "t") as run:
        run.phase("One")
        run.info("a")
        run.phase("Two")
        run.error("b")
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    import re
    for target in re.findall(r'href="#(e\d+)"', page):
        assert f'id="{target}"' in page
    assert "✕ 1" in page  # the phase with an error is flagged in the navigation


def test_long_bar_labels_are_shortened_but_keep_the_full_text_in_the_tooltip():
    long = "MR-PRE-007 altitude_scale_invariance_with_a_very_long_descriptive_name (n=12)"
    out = render_chart(BarChart("Bars", [long], [0.5]), "b")
    assert "…" in out.split("bar-label")[1].split("</text>")[0] and f"<title>{long}: 0.50</title>" in out


def test_line_chart_end_labels_show_only_the_value_so_they_cannot_be_clipped():
    chart = LineChart("t", [Series("Hybrid (LinUCB + Qwen + RAG)", [0, 1], [0, 9.5], 2), Series("Random baseline", [0, 1], [0, 3.0], 1)])
    out = render_chart(chart, "c")
    labels = [seg.split("</text>")[0].split(">")[-1] for seg in out.split('class="end-label"')[1:]]
    assert labels == ["9.50", "3.00"] and "Hybrid (LinUCB + Qwen + RAG)" in out  # names live in the legend
