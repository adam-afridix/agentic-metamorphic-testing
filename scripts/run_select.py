"""Select MRs for VisDrone images with a contextual bandit (optionally with Qwen + RAG) and evaluate it.

Usage (from the repo root):
    python scripts/run_select.py                              # bandit vs random baseline, simulated reward
    python scripts/run_select.py --steps 1500 --modes bandit,random
    python scripts/run_select.py --modes hybrid --steps 20     # LinUCB shortlist + Qwen/RAG (needs Ollama)
    python scripts/run_select.py --execute --steps 100        # also run each chosen MR with YOLOv8
    python scripts/run_select.py --generated outputs/generated/accepted.json   # add Saim's generated MRs
Each mode writes outputs/selection/<mode>/ (run.json, steps.jsonl, state.json, summary.json).

The reward is SIMULATED. Regret, convergence and selection frequencies below describe learning
against that simulator, not real fault discovery in YOLOv8.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amt.bandit.context import ContextFeatures  # noqa: E402
from amt.bandit.linucb import DisjointLinUCB  # noqa: E402
from amt.bandit.param_policy import ParamPolicy  # noqa: E402
from amt.bandit.reward import SimulatedRewardProvider  # noqa: E402
from amt.core.config import load_config  # noqa: E402
from amt.core.visdrone import VisDroneDataset  # noqa: E402
from amt.knowledge.loaders import load_mr_knowledge_base  # noqa: E402
from amt.reporting import LoggedLLM, RunSession, Section, Table  # noqa: E402
from amt.reporting import helpers as rh  # noqa: E402
from amt.selection import metrics  # noqa: E402
from amt.selection.loop import SelectionLoop  # noqa: E402
from amt.selection.pool import load_pool  # noqa: E402
from amt.selection.store import RunStore  # noqa: E402

MODES = ("bandit", "hybrid", "random")


def build_contexts(cfg, dataset, image_ids, source, cache_path, detector=None, log=print):
    cache = {}
    if cache_path.exists():
        cache = {k: ContextFeatures.from_dict(v) for k, v in json.loads(cache_path.read_text(encoding="utf-8")).items()}
    missing = [i for i in image_ids if i not in cache]
    if missing:
        from amt.bandit.context import ContextExtractor, context_from_annotations

        log(f"computing {source} context for {len(missing)} images ...")
        if source == "detections":
            detector = detector or _detector(cfg)
            extractor = ContextExtractor(detector)
        for n, image_id in enumerate(missing, 1):
            sample = dataset.get(image_id)
            image = dataset.load_image(sample)
            cache[image_id] = (
                extractor.extract(image) if source == "detections"
                else context_from_annotations(image, dataset.load_annotations(sample))
            )
            if n % 50 == 0:
                log(f"  {n}/{len(missing)}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({k: v.to_dict() for k, v in cache.items()}), encoding="utf-8")
    return {i: cache[i] for i in image_ids}


def _detector(cfg):
    from amt.core.detector import YoloDetector

    return YoloDetector.from_config(cfg)


def build_selector(cfg, args):
    from amt.generation.llm_client import OllamaClient
    from amt.rag.embedder import SentenceEmbedder
    from amt.rag.index import RagIndex
    from amt.selection.selector import MRSelector

    client = OllamaClient.from_config(cfg, **({"model": args.model} if args.model else {}))
    if not client.is_available():
        sys.exit(f"Ollama is not reachable at {client.host} or model '{client.model}' is not installed.")
    embedder = SentenceEmbedder.from_config(cfg)
    index_dir = Path(cfg["paths"]["rag_index"])
    try:
        index = RagIndex.load(index_dir, embedder)
    except (FileNotFoundError, ValueError):
        index = RagIndex.from_config(cfg, embedder)
        index.save(index_dir)
    return MRSelector(client, index, shortlist_size=args.shortlist, knowledge_k=cfg["rag"]["top_k"])


def print_table(summaries):
    cols = ("mode", "steps", "mean reward", "total regret", "regret/step (last 50)", "best-MR rate (last 50)", "converged at")
    rows = []
    for mode, s in summaries.items():
        rows.append((
            mode, s["steps"], f"{s['mean_reward']:.3f}", f"{s.get('total_regret', float('nan')):.1f}",
            f"{s.get('mean_regret_last_window', float('nan')):.3f}",
            f"{s.get('optimal_choice_rate_last_window', float('nan')):.2f}",
            "-" if s.get("convergence_step") is None else s["convergence_step"],
        ))
    widths = [max(len(str(c)), *(len(str(r[i])) for r in rows)) for i, c in enumerate(cols)]
    for line in (cols, *rows):
        print("  ".join(str(v).ljust(w) for v, w in zip(line, widths)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--modes", default="bandit,random", help=f"comma-separated, from {', '.join(MODES)}")
    ap.add_argument("--n-images", type=int, default=150, help="images sampled from the dataset to draw steps from")
    ap.add_argument("--context-source", choices=("detections", "annotations"), default="detections")
    ap.add_argument("--alpha", type=float, default=0.5, help="LinUCB exploration weight")
    ap.add_argument("--param-policy", choices=("ucb1", "thompson"), default="ucb1")
    ap.add_argument("--noise", type=float, default=0.1, help="std of the simulated reward noise")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--execute", action="store_true", help="run each chosen MR with YOLOv8 and store the ExecutionResult")
    ap.add_argument("--generated", default=None, help="accepted.json from run_generate.py to add to the MR pool")
    ap.add_argument("--shortlist", type=int, default=4, help="hybrid mode: MRs the bandit hands to Qwen")
    ap.add_argument("--model", default=None, help="hybrid mode: Ollama model")
    ap.add_argument("--resume", action="store_true", help="continue a previous run in --out (bandit/hybrid only)")
    ap.add_argument("--report-images", type=int, default=6, help="with --execute: real YOLO runs shown with pictures in the report")
    ap.add_argument("--window", type=int, default=50, help="steps per window for the late-run and convergence metrics")
    ap.add_argument("--tolerance", type=float, default=0.1, help="convergence: average regret per step at or below this")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "selection"))
    args = ap.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad or not modes:
        ap.error(f"--modes must be from {MODES}, got {bad or 'nothing'}")

    out = Path(args.out)
    run = RunSession(out, "MR selection run", "A contextual bandit chooses which MR to run on which VisDrone photo; rewards are simulated.",
                     meta={"modes": ", ".join(modes), "steps": args.steps, "seed": args.seed, "reward": "simulated", "real YOLO runs": "yes" if args.execute else "no"})
    with run:
        return _select(args, modes, run, out)


def _select(args, modes, run: RunSession, out: Path) -> int:
    cfg = load_config()
    run.phase("MR pool", "Only validated MRs are allowed. Generated MRs given with --generated are re-checked with today's checker.")
    pool, dropped = load_pool(load_mr_knowledge_base(), args.generated)
    for d in dropped:
        run.warn(f"Generated MR {d['mr_id']} left out", "; ".join(d["errors"]))
        print(f"left out generated MR {d['mr_id']}: {'; '.join(d['errors'])}")
    run.success(f"Pool ready: {len(pool)} MRs", tables=[rh.mr_table(pool)])
    print(f"MR pool: {len(pool)} validated MRs")
    names = {m.mr_id: m.name for m in pool}

    run.phase("Photos", "A random sample of the test photos is read once; each photo is summarised in four numbers (large vehicles, object sizes, border objects, brightness).")
    dataset = VisDroneDataset(cfg["paths"]["dataset_root"])
    rng = np.random.default_rng(args.seed)
    image_ids = sorted(dataset.ids()[i] for i in rng.choice(len(dataset), min(args.n_images, len(dataset)), replace=False))
    detector = _detector(cfg) if args.execute else None
    contexts = build_contexts(cfg, dataset, image_ids, args.context_source, out / f"contexts_{args.context_source}.json", detector)
    kinds = {}
    for c in contexts.values():
        kinds[c.bucket()] = kinds.get(c.bucket(), 0) + 1
    run.success(f"{len(image_ids)} photos ready ({args.context_source} context)", tables=[Table(["Kind of photo", "How many"], [[k, v] for k, v in sorted(kinds.items())])])

    execute, executions = None, []
    if args.execute:
        from amt.reporting.visuals import execution_images, trace_execution

        def execute(mr, params, image_id):
            sample = dataset.get(image_id)
            image = dataset.load_image(sample)
            trace = trace_execution(mr, image, detector, params, image_id)
            executions.append(trace.result)
            if len(executions) <= args.report_images:  # pictures for the first few runs only, to keep the report small
                run.info(f"Real YOLO run {len(executions)}: “{mr.name}”", "YOLO on the original photo, YOLO on the changed photo, and how they compare.",
                         facts=rh.execution_facts(trace.result), images=execution_images(trace, image, dataset.load_annotations(sample)))
            return trace.result

    selector = build_selector(cfg, args) if "hybrid" in modes else None
    if selector is not None:
        selector.client = LoggedLLM(selector.client, run, verbose=False)
    reward = SimulatedRewardProvider(seed=args.seed, noise=args.noise)
    summaries, runs = {}, {}
    for mode in modes:
        run.phase(f"Policy: {rh.MODE_NAME[mode]}", f"{args.steps} steps. Reward is simulated.")
        store = RunStore(out / mode)
        bandit = params = None
        start = 0
        if args.resume and mode != "random" and store.load_state():
            bandit, params = store.load_state()
            start = len(store.read_steps())
            run.info("Resuming a previous run", f"Continuing after {start} saved steps with the saved learner state.")
            print(f"[{mode}] resuming after {start} steps")
        else:
            store.reset()
        store.write_run({"mode": mode, "args": vars(args), "pool": [m.mr_id for m in pool], "images": image_ids,
                         "reward": "simulated", "start_step": start})
        loop = SelectionLoop(
            pool, reward, mode=mode, seed=args.seed, selector=selector, execute=execute,
            bandit=bandit or DisjointLinUCB(5, alpha=args.alpha, seed=args.seed),
            param_policy=params or ParamPolicy(args.param_policy, seed=args.seed),
        )
        loop.run(args.steps, image_ids, contexts, store=store, start_step=start,
                 log=lambda msg: (print(msg), run.info("Progress", msg)))
        steps = store.read_steps()
        runs[mode] = steps
        summaries[mode] = metrics.summarize(steps, window=args.window, tolerance=args.tolerance)
        store.write_summary(summaries[mode])
        sm = summaries[mode]
        run.success(f"{rh.MODE_NAME[mode]} finished", facts={"steps": sm["steps"], "mean reward": round(sm["mean_reward"], 3), "total regret": round(sm.get("total_regret", float("nan")), 1)})

    print()
    print_table(summaries)
    for mode, s in summaries.items():
        if mode == "random":
            continue
        print(f"\nMR chosen per context ({mode}, top 3 per context):")
        for bucket, freq in s["selection_frequency_by_context"].items():
            top = ", ".join(f"{mr} {share:.0%}" for mr, share in list(freq.items())[:3])
            print(f"  {bucket:<32} {top}")
    print("\nRewards are simulated: this shows the bandit learning the simulator, not finding real YOLOv8 faults.")
    print(f"wrote {out}")

    charts = rh.curves(runs)
    for mode in modes:
        if mode != "random":
            charts.append(rh.frequency_heat(f"Which MR does the {mode} policy pick for each kind of photo?", summaries[mode]["selection_frequency_by_context"], names))
    run.section(Section("Learning results (simulated reward)", "Lower regret is better. Rewards are simulated, so this shows the learning works, not that real YOLO faults were found.",
                        tables=[rh.metrics_table(summaries)], charts=charts))
    if executions:
        app = [r for r in executions if r.applicable]
        chart = rh.violation_chart(executions, names)
        run.section(Section("Real YOLO runs", f"{len(executions)} MR runs; {len(app)} applicable, {sum(r.violation for r in app)} violations. Pictures are shown for the first {min(args.report_images, len(executions))}.",
                            charts=[chart] if chart else []))
    best = min(summaries, key=lambda m: summaries[m].get("total_regret", float("inf")))
    run.summary = {"Policies": ", ".join(modes), "Steps each": args.steps, "Lowest regret": (best, f"{summaries[best].get('total_regret', float('nan')):.1f}")}
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
