import importlib.util
import json
from pathlib import Path

from amt.generation.pipeline import run_pipeline
from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge

KB = load_mr_knowledge_base()
ROOT = Path(__file__).resolve().parents[1]


def mr_json(name, ttype="scale_and_pad", **over):
    d = {
        "name": name,
        "description": "d",
        "transform": {"type": ttype, "params": {"scale": 0.7}, "param_space": {"scale": [0.6, 0.7, 0.8]}, "affects_boxes": True},
        "relation": {
            "type": "subset_preserving",
            "box_mapping": "scale_about_center",
            "compare": {"restrict_to_classes": [6, 9], "min_recall_of_source": 0.8},
        },
        "applicability": {"image_conditions": ["contains_large_vehicles"], "target_classes": [6, 9]},
        "visdrone_rationale": "r",
        "tags": ["geometric", "scale", "altitude"],
    }
    d.update(over)
    return d


def gray_json(name):
    return {
        "name": name,
        "description": "d",
        "transform": {"type": "grayscale", "params": {}, "param_space": None, "affects_boxes": False},
        "relation": {"type": "invariant", "box_mapping": "identity", "compare": {"min_f1_agreement": 0.8}},
        "applicability": {"image_conditions": ["night"], "target_classes": "all"},
        "visdrone_rationale": "r",
        "tags": ["colour", "night"],
    }


class Scripted:
    model = "stub"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, json_mode=False, temperature=None, seed=None):
        self.calls += 1
        return json.dumps(self.replies.pop(0))


def test_pipeline_accepts_fixes_rejects_and_drops_duplicates():
    good = mr_json("big_vehicle_scale")
    broken = mr_json("broken_one", ttype="warp_speed")
    unfixable = mr_json("unfixable", ttype="warp_speed")
    seed_dup = KB[6].model_dump(exclude_none=True)  # same signature as predefined altitude MR
    seed_dup.update(name="my_altitude_copy")
    client = Scripted(
        [
            {"mrs": [good, broken, unfixable, seed_dup]},
            gray_json("broken_one"),  # fix for broken_one
            mr_json("unfixable", ttype="warp_speed"),  # fix does not improve
        ]
    )
    logs = []
    res = run_pipeline(client, load_visdrone_knowledge(), KB, n_total=4, per_call=4, log=logs.append)
    assert [m.name for m in res.accepted] == ["big_vehicle_scale", "broken_one"]
    assert all(m.status == "validated" and m.signature for m in res.accepted)
    assert [r["mr_id"] for r in res.rejected] == ["MR-GEN-0003"]
    assert [d.duplicate_of for _, d in res.redundant] == ["MR-PRE-007"]
    s = res.stats
    assert (s["generated"], s["valid_first_try"], s["fixed"], s["rejected"], s["redundant"], s["accepted"]) == (4, 2, 1, 1, 1, 2)
    assert s["fix_calls"] == 2 and client.calls == 3


def test_pipeline_survives_unusable_reply():
    class Garbage(Scripted):
        def chat(self, *a, **k):
            return "sorry, no"

    res = run_pipeline(Garbage([]), load_visdrone_knowledge(), KB, n_total=3, per_call=3)
    assert res.accepted == [] and res.stats["parse_errors"] == 1


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_cluster_script_writes_report(tmp_path):
    generated = tmp_path / "accepted.json"
    new = mr_json("night_gamma_shift", ttype="brightness", tags=["night"]).copy()
    new.update(
        mr_id="MR-GEN-0001", source="llm_generated", status="validated",
        transform={"type": "brightness", "params": {"factor": 0.6}, "param_space": {"factor": [0.5, 0.6]}, "affects_boxes": False},
        relation={"type": "invariant", "box_mapping": "identity", "compare": {"min_f1_agreement": 0.8}},
    )
    generated.write_text(json.dumps([new]), encoding="utf-8")
    rc = load_script("run_cluster").main(["--generated", str(generated), "--out", str(tmp_path / "out")])
    assert rc == 0
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["n_mrs"] == len(KB) + 1
