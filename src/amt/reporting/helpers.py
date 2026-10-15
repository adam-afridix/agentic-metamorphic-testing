"""Turn the project's objects (MRs, contexts, scores, clusters, metrics) into report tables and charts."""
from __future__ import annotations

import platform
import sys

import numpy as np

from amt.bandit.context import ContextFeatures
from amt.bandit.eligibility import ineligibility_reasons, unchecked_conditions
from amt.core.schemas import ExecutionResult, MetamorphicRelation

from amt.core.transforms import apply_transform

from .events import Badge, BarChart, HeatTable, Image, LineChart, Series, Table
from .visuals import to_data_uri

# fixed colour slot per policy, so a mode keeps its colour in every chart
MODE_SLOT = {"bandit": 0, "random": 1, "hybrid": 2}
MODE_NAME = {"bandit": "Bandit (LinUCB)", "random": "Random baseline", "hybrid": "Hybrid (LinUCB + Qwen + RAG)"}


def _params(mr: MetamorphicRelation) -> str:
    space = mr.transform.param_space
    if space:
        return "; ".join(f"{k} in {v}" for k, v in space.items())
    return ", ".join(f"{k}={v}" for k, v in mr.transform.params.items()) or "none"


def mr_table(mrs: list[MetamorphicRelation], title: str = "", note: str = "") -> Table:
    rows = []
    for m in mrs:
        status = Badge(m.status, "good" if m.status == "validated" else ("bad" if m.status == "rejected" else "warn"))
        rows.append([
            m.mr_id, m.name, "starter" if m.source == "predefined" else "Qwen", m.transform.type, _params(m),
            m.relation.type, ", ".join(map(str, m.applicability.image_conditions)) or "any image",
            "all" if m.applicability.target_classes == "all" else ", ".join(map(str, m.applicability.target_classes)), status,
        ])
    return Table(["ID", "Name", "Origin", "Image change", "Allowed values", "Expected relation", "Needs (conditions)", "Classes", "Status"], rows, title, note)


def context_facts(ctx: ContextFeatures) -> dict:
    return {
        "Large vehicles present": Badge("yes", "good") if ctx.has_large_vehicles else Badge("no", "neutral"),
        "Small objects": f"{ctx.small_object_frac:.0%}",
        "Medium objects": f"{ctx.medium_object_frac:.0%}",
        "Large objects": f"{ctx.large_object_frac:.0%}",
        "Objects at the border": f"{ctx.border_density:.0%}",
        "Brightness": f"{ctx.brightness:.2f} (0 black, 1 white)",
        "Objects found": ctx.n_objects,
        "Context group": ctx.bucket(),
    }


def eligibility_table(pool: list[MetamorphicRelation], ctx: ContextFeatures) -> Table:
    rows = []
    for m in pool:
        reasons = ineligibility_reasons(m, ctx)
        unchecked = unchecked_conditions(m, ctx)
        note = "; ".join(reasons) if reasons else ("allowed" + (f" (could not check: {', '.join(unchecked)})" if unchecked else ""))
        rows.append([m.mr_id, m.name, Badge("allowed", "good") if not reasons else Badge("not allowed", "bad"), note])
    return Table(["ID", "MR", "Decision", "Why"], rows, "Which MRs may be used on this photo?")


def scores_table(eligible: list[MetamorphicRelation], scores: dict, shortlist: list[str] | None = None, chosen: str | None = None) -> Table:
    ranked = sorted(eligible, key=lambda m: -scores[m.mr_id].ucb)
    rows = []
    for m in ranked:
        s = scores[m.mr_id]
        tags = []
        if shortlist and m.mr_id in shortlist:
            tags.append(Badge("shortlist", "neutral"))
        if chosen == m.mr_id:
            tags.append(Badge("chosen", "good"))
        rows.append([m.mr_id, m.name, round(s.mean, 3), round(s.bonus, 3), round(s.ucb, 3), s.pulls, ", ".join(t.text for t in tags)])
    return Table(["ID", "MR", "Expected reward", "Uncertainty bonus", "Score (sum)", "Times tried", "Note"], rows,
                 "What the bandit currently believes",
                 "Score = expected reward + uncertainty bonus. A high bonus means the MR was rarely tried on photos like this one.")


def execution_facts(res: ExecutionResult) -> dict:
    if not res.applicable:
        return {"Verdict": Badge("not applicable", "warn"), "Why": res.evidence.get("reason", ""), "Objects before": res.n_source, "Objects after": res.n_followup}
    ev = res.evidence
    return {
        "Verdict": Badge("VIOLATION (answer changed too much)", "bad") if res.violation else Badge("passed (answers agree)", "good"),
        res.metric_name.replace("_", " "): f"{res.metric_value:.2f} (needs at least {ev['threshold']})",
        "Found again": ev["tp"], "Missed": ev["fn"], "New, unexpected": ev["fp"],
        "Parameters": ", ".join(f"{k}={v}" for k, v in res.params.items()) or "none",
    }


def cluster_tables(result, names: dict[str, str]) -> tuple[Table, HeatTable]:
    rows = []
    for c, members in result.clusters.items():
        rows.append([
            c, Badge("new area", "warn") if c in result.novel_clusters else Badge("covered", "good"),
            names[result.representatives[c]], ", ".join(f"{m} ({names[m]})" for m in members),
        ])
    table = Table(["Group", "Coverage", "Representative", "Members"], rows, "MR groups",
                  "A group made only of Qwen's MRs is a new area the starter set did not cover.")
    labels = [f"{i} {names[i]}" for i in result.ids]
    heat = HeatTable("How similar are the MRs? (1 = identical)", labels, [i for i in result.ids],
                     [[float(v) for v in row] for row in result.similarity], "Weighted overlap of what the MRs do, which classes and conditions they target, and their tags.")
    return table, heat


def _modes(runs: dict[str, list[dict]]) -> list[str]:
    return [m for m in ("bandit", "hybrid", "random") if runs.get(m)]


def _series(runs: dict[str, list[dict]], modes: list[str], value, cumulative: bool = False, window: int | None = None) -> list[Series]:
    out = []
    for mode in modes:
        steps = runs[mode]
        ys = np.array([value(s) for s in steps], dtype=float)
        xs = [s["step"] for s in steps]
        if cumulative:
            ys = np.cumsum(ys)
        elif window:
            ys = np.convolve(ys, np.ones(window) / window, mode="valid")
            xs = xs[window - 1:]
        out.append(Series(MODE_NAME[mode], xs, list(map(float, ys)), MODE_SLOT[mode]))
    return out


def curves(runs: dict[str, list[dict]]) -> list:
    """Learning curves for the policies in `runs` (mode -> step records)."""
    modes = _modes(runs)
    charts = []
    with_oracle = [m for m in modes if "regret" in runs[m][0]]
    if with_oracle:
        window = max(10, min(50, len(runs[with_oracle[0]]) // 4))
        charts.append(LineChart(
            "Total regret so far (lower is better)", _series(runs, with_oracle, lambda s: s["regret"], cumulative=True),
            "step", "regret", "Regret = how much less reward a choice earned than the best possible choice for that photo.", 1))
        charts.append(LineChart(
            f"Regret per step, averaged over {window} steps (lower is better)", _series(runs, with_oracle, lambda s: s["regret"], window=window),
            "step", "regret per step", "Shows how fast each policy stops making costly choices.", 3))
        charts.append(LineChart(
            f"Share of steps that picked the best MR, over {window}-step windows (higher is better)",
            _series(runs, with_oracle, lambda s: float(s["mr_id"] == s["best_mr_id"]), window=window),
            "step", "share", "Best MR = the one the simulator rates highest for that photo.", 2))
    charts.append(LineChart(
        "Total reward so far (higher is better)", _series(runs, modes, lambda s: s["reward"], cumulative=True), "step", "reward", "Simulated reward.", 1))
    return charts


def metrics_table(summaries: dict[str, dict]) -> Table:
    rows = []
    for mode, s in summaries.items():
        rows.append([
            MODE_NAME.get(mode, mode), s["steps"], round(s["mean_reward"], 3), round(s.get("total_regret", float("nan")), 1),
            round(s.get("mean_regret_last_window", float("nan")), 3), round(s.get("optimal_choice_rate_last_window", float("nan")), 2),
            s.get("convergence_step") if s.get("convergence_step") is not None else "never",
        ])
    return Table(["Policy", "Steps", "Mean reward", "Total regret", "Regret/step (last window)", "Best-MR rate (last window)", "Settled at step"], rows,
                 "Results on the simulated reward", "Lower regret is better. 'Settled' means average regret stayed under the tolerance from then on.")


def frequency_heat(title: str, freq: dict[str, dict[str, float]], mr_names: dict[str, str]) -> HeatTable:
    cols = sorted({mr for row in freq.values() for mr in row})
    return HeatTable(title, list(freq), [f"{c} {mr_names.get(c, '')}".strip() for c in cols],
                     [[freq[b].get(c) for c in cols] for b in freq], "Share of steps in each kind of photo (rows) that chose each MR (columns).")


def violation_chart(results: list[ExecutionResult], names: dict[str, str]) -> BarChart | None:
    by: dict[str, list[bool]] = {}
    for r in results:
        if r.applicable:
            by.setdefault(r.mr_id, []).append(r.violation)
    if not by:
        return None
    ids = sorted(by)
    return BarChart("Share of executions where YOLO's answer changed too much", [f"{i} {names.get(i, '')} (n={len(by[i])})" for i in ids],
                    [float(np.mean(by[i])) for i in ids], "Only runs that were applicable. The MR thresholds are untuned, so treat this as a demonstration, not a verdict on YOLOv8n.", 2, 1.0)


def environment_facts(cfg: dict, client=None) -> dict:
    facts = {"Python": sys.version.split()[0], "Platform": platform.platform(), "Config seed": cfg.get("seed")}
    try:
        import torch

        facts["PyTorch"] = torch.__version__
        facts["GPU"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)"
    except Exception as e:  # noqa: BLE001 - reported, not fatal
        facts["PyTorch"] = f"unavailable ({e})"
    if client is not None:
        facts["Language model"] = f"{client.model} via Ollama at {client.host}"
    facts["YOLO weights"] = cfg["paths"]["yolo_weights"].split("\\")[-1].split("/")[-1]
    facts["Image size / confidence"] = f"{cfg['detector']['imgsz']} px / {cfg['detector']['conf']}"
    return facts


def transform_gallery(mrs: list[MetamorphicRelation], image: np.ndarray, max_width: int = 360) -> list[Image]:
    """What each MR's image change does to one photo (using the MR's default parameters)."""
    out = []
    for mr in mrs:
        params = dict(mr.transform.params)
        changed = apply_transform(mr.transform.type, image, params).image
        shown = ", ".join(f"{k}={v}" for k, v in params.items()) or "no parameters"
        out.append(Image(f"{mr.name}", to_data_uri(changed, max_width), f"{mr.transform.type} ({shown})"))
    return out
