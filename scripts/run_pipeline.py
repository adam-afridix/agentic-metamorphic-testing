"""Run the whole system end to end and write an HTML report of everything that happened.

Usage (from the repo root; Ollama running with qwen3:4b):
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --walk-steps 12 --eval-steps 150 --n-generate 6
Writes outputs/runs/<timestamp>/report.html (open it in a browser), events.jsonl (the same log as data),
and the generated MRs, RAG index and selection runs next to them.

Stages, in order: setup checks -> knowledge -> RAG index -> MR generation and repair with Qwen ->
clustering -> MR pool -> photo features -> step-by-step walkthrough with real YOLO runs ->
learning evaluation (bandit vs hybrid vs random) -> results.
The reward is SIMULATED; see the report for what that means.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amt.bandit.context import context_from_detections  # noqa: E402
from amt.bandit.linucb import DisjointLinUCB  # noqa: E402
from amt.bandit.param_policy import ParamPolicy, param_combinations  # noqa: E402
from amt.bandit.reward import SimulatedRewardProvider  # noqa: E402
from amt.clustering.cluster import cluster_mrs  # noqa: E402
from amt.core.config import load_config  # noqa: E402
from amt.core.detector import YoloDetector  # noqa: E402
from amt.core.visdrone import VisDroneDataset  # noqa: E402
from amt.generation.llm_client import OllamaClient  # noqa: E402
from amt.generation.pipeline import run_pipeline  # noqa: E402
from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge  # noqa: E402
from amt.rag.embedder import SentenceEmbedder  # noqa: E402
from amt.rag.index import RagIndex  # noqa: E402
from amt.reporting import Badge, LoggedLLM, RunSession, Section, Table  # noqa: E402
from amt.reporting import helpers as rh  # noqa: E402
from amt.reporting.observers import generation_observer  # noqa: E402
from amt.reporting.visuals import detection_images, execution_images, trace_execution  # noqa: E402
from amt.selection import metrics  # noqa: E402
from amt.selection.loop import SelectionLoop  # noqa: E402
from amt.selection.pool import load_pool  # noqa: E402
from amt.selection.selector import MRSelector  # noqa: E402
from amt.selection.store import RunStore  # noqa: E402


# ----------------------------------------------------------------------------- stages

def stage_setup(run, S, cfg, args):
    run.phase("1. Setup and checks", "Before anything runs we check that every ingredient is present: the drone photos, the YOLO detector, "
              "the local language model (Qwen) and the graphics card. A missing ingredient stops the run here, with a clear message.")

    def retry_sleep(seconds):
        run.warn("Qwen did not answer; retrying", f"The request to Ollama failed (a connection problem, or the model got stuck repeating itself). Waiting {seconds} s, then trying again with a different random seed.")
        time.sleep(seconds)

    S.client = OllamaClient.from_config(cfg, sleep=retry_sleep, **({"model": args.model} if args.model else {}))
    run.info("Environment", "Versions and hardware this run used, so results can be reproduced.", facts=rh.environment_facts(cfg, S.client))
    if not S.client.is_available():
        run.error("Qwen is not available", f"Ollama is not reachable at {S.client.host} or model '{S.client.model}' is not installed.")
        raise RuntimeError("Ollama / Qwen not available")
    run.success("Qwen is available", f"Ollama answers and the model '{S.client.model}' is installed.")
    S.llm = LoggedLLM(S.client, run)

    S.dataset = VisDroneDataset(cfg["paths"]["dataset_root"])
    run.success("Drone photos found", "VisDrone test-dev: every photo has a matching annotation file (the real labels).", facts={"photos": len(S.dataset), "folder": cfg["paths"]["dataset_root"].split("\\")[-1]})
    t = time.perf_counter()
    S.detector = YoloDetector.from_config(cfg)
    run.success("YOLOv8n loaded", "This is the model under test. It was trained on COCO (everyday photos), not on drone photos.",
                facts={"device": S.detector.device, "confidence threshold": cfg["detector"]["conf"]}, duration=time.perf_counter() - t)
    run.info("Known limitation of the detector", "YOLOv8n only knows COCO classes, so it can detect person, bicycle, car, motorcycle, bus and truck. "
             "VisDrone's van, tricycle and awning-tricycle classes can never be detected. MRs that target them will never be offered a photo where they apply.")


def stage_knowledge(run, S, cfg):
    run.phase("2. Knowledge: what we know about drone photos", "The system starts from fixed facts about the VisDrone data and a small set of hand-written starter MRs. "
              "An MR (metamorphic relation) says: if I change a photo in this way, the detector's answer should change in that way (or not at all).")
    S.knowledge = load_visdrone_knowledge()
    S.kb = load_mr_knowledge_base()
    classes = Table(["Class id", "Name"], [[k, v] for k, v in S.knowledge["classes"].items()], "Object classes")
    groups = Table(["Group", "Classes"], [[g, ", ".join(S.knowledge["classes"][str(i)] for i in ids)] for g, ids in S.knowledge["class_groups"].items()], "Class groups used for photo features")
    run.info("VisDrone knowledge loaded", "These facts are given to Qwen when it invents MRs, and are searchable later (RAG).\n\n" + "\n".join(f"• {f}" for f in S.knowledge["scene_facts"]),
             facts={"scene facts": len(S.knowledge["scene_facts"]), "robustness concerns": len(S.knowledge["robustness_concerns"])}, tables=[classes, groups])
    run.info("Starter MRs loaded", f"{len(S.kb)} hand-written MRs. They are the examples Qwen learns the format from, and the first members of the MR pool.",
             tables=[rh.mr_table(S.kb, "Starter MRs")])
    S.showcase = S.dataset.load_image(S.dataset[0])
    run.info("What each starter MR does to a photo", f"The same photo ({S.dataset[0].image_id}) with each MR's image change applied, using the MR's default setting.",
             images=rh.transform_gallery(S.kb, S.showcase))


def stage_rag(run, S, cfg, run_dir):
    run.phase("3. RAG: a searchable memory of the knowledge", "RAG means 'retrieval-augmented generation'. We turn every fact and every MR into a short text snippet, "
              "convert each snippet into numbers that capture its meaning (an embedding), and store them in a search index. Later, Qwen is shown the snippets that best match the photo in front of it.")
    t = time.perf_counter()
    S.rag = RagIndex.from_config(cfg, SentenceEmbedder.from_config(cfg))
    S.rag.save(run_dir / "rag_index")
    kinds: dict[str, int] = {}
    for d in S.rag.documents:
        kinds[d.kind] = kinds.get(d.kind, 0) + 1
    run.success("Search index built", "Each snippet is now a point in meaning-space; similar meanings sit close together.",
                facts={"snippets": len(S.rag.documents), **{f"{k} snippets": v for k, v in kinds.items()}, "embedding model": S.rag.embedder.name}, duration=time.perf_counter() - t)
    tables = []
    for q in ("a dark photo taken at night", "scene with many trucks and buses", "lots of tiny objects near the edge of the photo"):
        hits = S.rag.search(q, k=3)
        tables.append(Table(["Similarity", "Kind", "Snippet"], [[round(h.score, 2), h.document.kind, h.document.text[:150]] for h in hits], f"Search: “{q}”"))
    run.info("Does the search find sensible things?", "Three test searches. If the top results are on topic, the memory works.", tables=tables)


def stage_generation(run, S, cfg, args, run_dir):
    run.phase("4. Inventing new MRs with Qwen, then checking and repairing them",
              "Qwen is asked to propose new MRs. Each proposal is checked for three things: is it well formed, does its image change actually run, "
              "and does it describe the change honestly. Proposals with problems go back to Qwen together with the list of problems. "
              "A proposal that cannot be repaired is rejected.")
    result = run_pipeline(S.llm, S.knowledge, S.kb, n_total=args.n_generate, per_call=args.per_call, max_fix_iterations=args.max_fix,
                          seed=args.seed, observer=generation_observer(run))
    S.generated = result
    gen_dir = run_dir / "generated"
    gen_dir.mkdir(exist_ok=True)
    dump = lambda mrs: [m.model_dump(exclude_none=True) for m in mrs]  # noqa: E731
    (gen_dir / "accepted.json").write_text(json.dumps(dump(result.accepted), indent=2), encoding="utf-8")
    (gen_dir / "rejected.json").write_text(json.dumps(result.rejected, indent=2), encoding="utf-8")
    (gen_dir / "summary.json").write_text(json.dumps(result.stats, indent=2), encoding="utf-8")
    S.accepted_path = gen_dir / "accepted.json"
    s = result.stats
    run.success("Generation finished", f"{s['generated']} proposals in, {s['accepted']} accepted.", facts={
        "proposed": s["generated"], "valid first time": s["valid_first_try"], "repaired then accepted": s["fixed"], "rejected": s["rejected"],
        "near-duplicates": s["redundant"], "repair calls to Qwen": s["fix_calls"], "total Qwen calls": S.llm.calls, "time": f"{s['seconds']} s"})
    if result.accepted:
        run.info("What the accepted MRs do to a photo", f"Applied to photo {S.dataset[0].image_id} with each MR's default setting.", images=rh.transform_gallery(result.accepted, S.showcase))
    weak = [m for m in result.accepted if any(isinstance(v, (int, float)) and abs(v) <= 1 for k, vals in (m.transform.param_space or {}).items() if k in ("angle", "degrees") for v in vals)]
    for m in weak:
        run.warn(f"“{m.name}” allows a tiny change", "One of its allowed settings is 1 degree or less. That almost does not change the photo, so tests with that setting say little. The checker only rejects a change of exactly zero.")
    if any(isinstance(m.applicability.target_classes, list) and set(m.applicability.target_classes) <= {5, 7, 8} for m in result.accepted):
        run.warn("An accepted MR targets classes YOLOv8n cannot detect", "It will stay in the pool but is never offered, because no photo will have detections of those classes.")


def stage_clustering(run, S):
    run.phase("5. Clustering: which MRs are similar?", "MRs are compared by what they do (image change, relation type), which classes and conditions they target, and their tags. "
              "Similar MRs are grouped. A group made only of Qwen's MRs is a new area the starter set did not cover.")
    mrs = S.kb + S.generated.accepted
    t = time.perf_counter()
    S.clusters = cluster_mrs(mrs)
    names = {m.mr_id: m.name for m in mrs}
    table, heat = rh.cluster_tables(S.clusters, names)
    S.names = names
    novel = len(S.clusters.novel_clusters)
    run.success(f"{len(S.clusters.clusters)} groups found", f"{novel} of them contain only Qwen's MRs.", facts={"MRs clustered": len(mrs), "groups": len(S.clusters.clusters), "new areas": novel},
                tables=[table], duration=time.perf_counter() - t)
    S.cluster_table, S.cluster_heat = table, heat


def stage_pool(run, S):
    run.phase("6. The MR pool", "Only MRs that pass the current checker are allowed into the pool the bandit chooses from. "
              "Generated MRs are re-checked here, in case the checker has become stricter since they were written.")
    S.pool, dropped = load_pool(S.kb, S.accepted_path)
    for d in dropped:
        run.warn(f"{d['mr_id']} left out of the pool", "; ".join(d["errors"]))
    run.success(f"Pool ready: {len(S.pool)} MRs", f"{len(S.kb)} starter MRs + {len(S.pool) - len(S.kb)} from Qwen.", tables=[rh.mr_table(S.pool, "The pool")])
    S.names.update({m.mr_id: m.name for m in S.pool})


def stage_photos(run, S, cfg, args):
    run.phase("7. Reading the photos", "For every photo we run YOLO once and summarise the scene in four numbers: are there large vehicles, how big are the objects, "
              "how many are at the border, and how bright is the photo. These four numbers are the 'context' the bandit uses to decide which MR suits which photo.")
    rng = np.random.default_rng(args.seed)
    S.image_ids = sorted(S.dataset.ids()[i] for i in rng.choice(len(S.dataset), min(args.n_images, len(S.dataset)), replace=False))
    S.contexts, S.dets = {}, {}
    t = time.perf_counter()
    for n, image_id in enumerate(S.image_ids, 1):
        image = S.dataset.load_image(S.dataset.get(image_id))
        S.dets[image_id] = S.detector.predict(image)
        S.contexts[image_id] = context_from_detections(image, S.dets[image_id])
        if n % max(1, len(S.image_ids) // 4) == 0:
            run.info(f"Read {n} of {len(S.image_ids)} photos", f"{time.perf_counter() - t:.0f} s so far.")
    kinds: dict[str, int] = {}
    for c in S.contexts.values():
        kinds[c.bucket()] = kinds.get(c.bucket(), 0) + 1
    run.success(f"{len(S.image_ids)} photos read", "A random sample of the test photos (fixed by the seed).", duration=time.perf_counter() - t,
                tables=[Table(["Kind of photo", "How many"], [[k, v] for k, v in sorted(kinds.items())], "Photos by kind")])
    for image_id in S.image_ids[:3]:
        image = S.dataset.load_image(S.dataset.get(image_id))
        gts = S.dataset.load_annotations(S.dataset.get(image_id))
        run.info(f"Example photo {image_id}", S.contexts[image_id].describe(), facts=rh.context_facts(S.contexts[image_id]), images=detection_images(image, S.dets[image_id], gts))


def stage_walkthrough(run, S, cfg, args, run_dir):
    run.phase("8. Step-by-step walkthrough with real YOLO runs",
              f"Now the system runs {args.walk_steps} steps in 'hybrid' mode, slowly and with full detail. Each step: draw a photo, decide which MRs are allowed, "
              "let the bandit score them, let Qwen choose from the best few using the retrieved facts, choose the strength of the image change, run YOLO on the original and changed photo, "
              "compare the results, then learn from the reward. Rewards here are simulated.")
    S.executions = []
    selector = MRSelector(S.llm, S.rag, shortlist_size=args.shortlist, knowledge_k=cfg["rag"]["top_k"])

    def execute(mr, params, image_id):
        sample = S.dataset.get(image_id)
        image, gts = S.dataset.load_image(sample), S.dataset.load_annotations(sample)
        t = time.perf_counter()
        trace = trace_execution(mr, image, S.detector, params, image_id)
        res = trace.result
        S.executions.append(res)
        text = ("YOLO looks at the original photo. The photo is then changed (" + mr.transform.type + "). YOLO looks at the changed photo. "
                "The first set of boxes is moved in exactly the same way as the photo and compared with the second set: a box that matches is 'found again'.")
        if not res.applicable:
            text += " This time YOLO found nothing usable in the original photo, so there is nothing to compare and the MR is not applicable."
        run.info(f"Running “{mr.name}” on this photo", text, facts=rh.execution_facts(res), images=execution_images(trace, image, gts), duration=time.perf_counter() - t)
        return res

    def observer(event, **d):
        total = args.walk_steps
        if event == "step_start":
            image_id = d["image_id"]
            run.group(f"Step {d['step'] + 1} of {total} · photo {image_id}")
            sample = S.dataset.get(image_id)
            run.info("A photo is drawn", f"Photos are drawn at random (fixed by the seed). {d['ctx'].describe()}", facts=rh.context_facts(d["ctx"]),
                     images=detection_images(S.dataset.load_image(sample), S.dets[image_id], S.dataset.load_annotations(sample)))
        elif event == "eligibility":
            run.info("Which MRs may be used on this photo?", "An MR is allowed only if it is validated, the photo satisfies its conditions, and the classes it targets were detected.",
                     facts={"allowed": f"{len(d['eligible'])} of {len(d['pool'])}"}, tables=[rh.eligibility_table(d["pool"], d["ctx"])])
        elif event == "scores":
            run.info("The bandit scores every allowed MR", "LinUCB keeps one small model per MR and uses the photo's four numbers to estimate how rewarding that MR will be here. "
                     "It adds a bonus for MRs it knows little about, so it keeps exploring.", tables=[rh.scores_table(d["eligible"], d["scores"])])
        elif event == "selection":
            sel, mr = d["selection"], d["mr"]
            if sel is None:
                run.info(f"The bandit picks “{mr.name}”", "It has the highest score.")
            elif sel.source == "llm":
                run.success(f"Qwen picks “{mr.name}”", f"Qwen's reason: {sel.reason}", facts={"shortlist offered to Qwen": ", ".join(sel.shortlist)})
            elif sel.source == "single":
                run.info(f"Only one MR is possible: “{mr.name}”", "Qwen is not asked when there is nothing to choose between.")
            else:
                run.warn(f"Qwen's answer could not be used; falling back to “{mr.name}”", f"{sel.error}\n\nThe bandit's own top choice is used instead, so a language-model problem never stops the run.", facts={"shortlist": ", ".join(sel.shortlist)})
        elif event == "params":
            mr, policy = d["mr"], d["policy"]
            combos = param_combinations(mr)
            if len(combos) > 1 and policy is not None:
                stats = policy.stats.get(mr.mr_id, {})
                from amt.bandit.param_policy import arm_key

                rows = [[", ".join(f"{k}={v}" for k, v in c.items()), int(stats.get(arm_key(c), [0, 0])[0]),
                         round(stats[arm_key(c)][1] / stats[arm_key(c)][0], 3) if stats.get(arm_key(c), [0])[0] else "–",
                         Badge("chosen", "good") if c == d["params"] else ""] for c in combos]
                untried = any(r[1] == 0 for r in rows)
                run.info("The strength of the image change is chosen", f"A second, simpler learner ({policy.kind.upper()}) picks one of the MR's allowed values. "
                         + ("Values never tried are tried first, so this pick is exploration." if untried and policy.kind == "ucb1" else "It balances the best average so far against how rarely each value was tried."),
                         tables=[Table(["Value", "Times tried", "Average reward", ""], rows)])
            else:
                run.info("No strength to choose", f"“{mr.name}” has no adjustable setting.")
        elif event == "step_end":
            rec, bandit = d["record"], d["bandit"]
            best = S.names.get(rec.get("best_mr_id"), "?")
            run.info("Reward and learning", "The reward is simulated: a made-up score of how informative this MR is for this kind of photo, plus a little noise. "
                     "The bandit updates only the MR it used; the strength learner updates the value it used.", facts={
                         "Simulated reward": round(rec["reward"], 3), "Expected reward of this choice": round(rec["expected"], 3),
                         "Best possible MR here": f"{best} ({rec['best_expected']:.3f})", "Regret (missed reward)": round(rec["regret"], 3),
                         "Times this MR has now been tried": bandit.arms[rec["mr_id"]].pulls})

    store = RunStore(run_dir / "selection" / "walkthrough")
    loop = SelectionLoop(S.pool, SimulatedRewardProvider(seed=args.seed, noise=args.noise), mode="hybrid", seed=args.seed, selector=selector, execute=execute,
                         bandit=DisjointLinUCB(5, alpha=args.alpha, seed=args.seed), param_policy=ParamPolicy(args.param_policy, seed=args.seed), observer=observer)
    t = time.perf_counter()
    S.walk_records = loop.run(args.walk_steps, S.image_ids, S.contexts, store=store)
    run.group("")
    app = [r for r in S.executions if r.applicable]
    run.success("Walkthrough finished", "Every step above was saved to disk (photo, MR, parameters, reward, seed, Qwen's decision, YOLO result).",
                facts={"steps": len(S.walk_records), "MR runs applicable": len(app), "violations": sum(r.violation for r in app), "Qwen's choices used": sum(1 for r in S.walk_records if r["selection"] and r["selection"]["source"] == "llm"),
                       "Qwen fallbacks": sum(1 for r in S.walk_records if r["selection"] and r["selection"]["source"] == "fallback")}, duration=time.perf_counter() - t)


def stage_evaluation(run, S, cfg, args, run_dir):
    run.phase("9. Does the learning work? Bandit vs hybrid vs random",
              f"Now {args.eval_steps} steps for each of three policies on the same photos and the same reward noise, so the comparison is fair. "
              "Random picks any allowed MR. The bandit learns from rewards. Hybrid lets Qwen choose among the bandit's top MRs. "
              "To keep the log readable, individual Qwen calls are not listed here, only counts and any failures.")
    reward = SimulatedRewardProvider(seed=args.seed, noise=args.noise)
    S.runs, S.summaries = {}, {}
    S.llm.verbose = False
    calls_before = S.llm.calls
    for mode in ("bandit", "random", "hybrid"):
        selector = MRSelector(S.llm, S.rag, shortlist_size=args.shortlist, knowledge_k=cfg["rag"]["top_k"]) if mode == "hybrid" else None
        run.group(rh.MODE_NAME[mode])
        run.info(f"Running {rh.MODE_NAME[mode]}", {"bandit": "LinUCB picks the MR and a second learner picks its strength; both learn from every reward.",
                                                     "random": "Picks any allowed MR and any allowed value. Nothing is learned. This is the yardstick.",
                                                     "hybrid": "LinUCB shortlists, Qwen (helped by the retrieved facts) picks. Qwen is slower, so this takes the longest."}[mode])
        store = RunStore(run_dir / "selection" / mode)
        loop = SelectionLoop(S.pool, reward, mode=mode, seed=args.seed, selector=selector, bandit=DisjointLinUCB(5, alpha=args.alpha, seed=args.seed),
                             param_policy=ParamPolicy(args.param_policy, seed=args.seed))
        t = time.perf_counter()
        loop.run(args.eval_steps, S.image_ids, S.contexts, store=store)
        steps = store.read_steps()
        S.runs[mode] = steps
        S.summaries[mode] = metrics.summarize(steps, window=args.window, tolerance=args.tolerance)
        store.write_summary(S.summaries[mode])
        sm = S.summaries[mode]
        run.success(f"{rh.MODE_NAME[mode]} finished", "", facts={"steps": sm["steps"], "mean reward": round(sm["mean_reward"], 3), "total regret": round(sm["total_regret"], 1),
                                                                "settled at step": sm["convergence_step"] if sm["convergence_step"] is not None else "never"}, duration=time.perf_counter() - t)
    run.group("")
    S.llm.verbose = True
    run.info("Qwen usage in this stage", "Every Qwen call made while the hybrid policy ran.", facts={"calls in this stage": S.llm.calls - calls_before, "calls failed (whole run)": S.llm.failures,
                                                                                                 "average time per call (whole run)": f"{S.llm.seconds / max(S.llm.calls, 1):.1f} s"})


def build_results(run, S, args):
    s = S.generated.stats
    run.section(Section("What was generated", f"Qwen proposed {s['generated']} MRs; {s['accepted']} were accepted after checking and repair, {s['rejected']} rejected, {s['redundant']} dropped as near-duplicates.",
                        facts={"valid first time": s["valid_first_try"], "repaired": s["fixed"], "repair calls": s["fix_calls"]},
                        tables=[rh.mr_table(S.generated.accepted, "Accepted MRs from Qwen")] if S.generated.accepted else []))
    run.section(Section("How the MRs group", "Each group is a family of similar MRs. 'New area' groups contain only Qwen's MRs.", tables=[S.cluster_table], charts=[S.cluster_heat]))

    app = [r for r in S.executions if r.applicable]
    exec_rows = [[r["step"] + 1, r["image_id"], f"{S.names[r['mr_id']]}", ", ".join(f"{k}={v}" for k, v in r["params"].items()) or "–",
                  (Badge("not applicable", "warn") if not r["execution"]["applicable"] else (Badge("violation", "bad") if r["execution"]["violation"] else Badge("passed", "good"))),
                  "–" if r["execution"]["metric_value"] is None else round(r["execution"]["metric_value"], 2), r["selection"]["source"] if r["selection"] else "bandit"] for r in S.walk_records]
    chart = rh.violation_chart(S.executions, S.names)
    run.section(Section("Real YOLO runs in the walkthrough", f"{len(app)} of {len(S.executions)} runs were applicable; {sum(r.violation for r in app)} of those showed a violation (YOLO's answer changed more than the MR allows). "
                        "Thresholds are untuned and YOLOv8n is weak on small aerial objects, so violations are common. Treat this as a demonstration of the mechanism.",
                        tables=[Table(["Step", "Photo", "MR", "Settings", "Verdict", "Score", "Chosen by"], exec_rows)], charts=[chart] if chart else []))

    comparison = {m: S.summaries[m] for m in ("bandit", "hybrid", "random")}
    charts = rh.curves(S.runs)
    for mode in ("bandit", "hybrid"):
        charts.append(rh.frequency_heat(f"Which MR does the {mode} policy pick for each kind of photo?", S.summaries[mode]["selection_frequency_by_context"], S.names))
    b, h, r = (S.summaries[m] for m in ("bandit", "hybrid", "random"))
    run.section(Section("Learning results (simulated reward)", f"{args.eval_steps} steps per policy on identical photos and reward noise.",
                        bullets=[f"Bandit total regret {b['total_regret']:.1f} vs random {r['total_regret']:.1f}: it wastes {100 * (1 - b['total_regret'] / r['total_regret']):.0f}% less reward than random choice.",
                                 f"Hybrid total regret {h['total_regret']:.1f} vs bandit {b['total_regret']:.1f}: " + ("Qwen's choices did not improve on the bandit alone." if h["total_regret"] >= b["total_regret"] else "Qwen's choices were slightly better than the bandit alone."),
                                 "One run with one seed. Differences between bandit and hybrid are small; do not read more into them than that."],
                        tables=[rh.metrics_table(comparison)], charts=charts))
    run.section(Section("What this does and does not show", bullets=[
        "It shows the whole chain works end to end: generation, checking, clustering, photo features, retrieval, learning, real YOLO execution and logging.",
        "The reward is simulated. It encodes assumptions (for example that blur matters more on small objects). A policy that learns it proves the learning machinery works, not that those MRs find real faults in YOLOv8n.",
        "MR checks are static: they show an MR is well formed and executable, not that it is a good test.",
        "MR thresholds are untuned. YOLOv8n is COCO-trained and cannot detect vans or tricycles.",
        "Replacing the simulated reward with one based on real execution results is a change to one component (the reward provider)."]))
    qwen = S.llm
    run.summary = {
        "Starter MRs": len(S.kb), "Generated MRs accepted": (f"{S.generated.stats['accepted']} of {S.generated.stats['generated']}", "after check and repair"), "MR pool": len(S.pool),
        "Photos read": len(S.image_ids), "Real YOLO runs": (f"{len(app)} applicable", f"{sum(x.violation for x in app)} violations"),
        "Bandit vs random": (f"{b['total_regret']:.0f} vs {r['total_regret']:.0f}", "total regret, lower is better"), "Hybrid regret": (f"{h['total_regret']:.0f}", "Qwen + bandit"),
        "Qwen calls": (qwen.calls, f"{qwen.failures} failed"),
    }


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-generate", type=int, default=6, help="MR proposals to request from Qwen")
    ap.add_argument("--per-call", type=int, default=3)
    ap.add_argument("--max-fix", type=int, default=3)
    ap.add_argument("--walk-steps", type=int, default=10, help="detailed steps with real YOLO runs and full evidence")
    ap.add_argument("--eval-steps", type=int, default=150, help="steps per policy in the learning comparison")
    ap.add_argument("--n-images", type=int, default=100, help="photos sampled from the dataset")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--param-policy", choices=("ucb1", "thompson"), default="ucb1")
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--shortlist", type=int, default=4)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--tolerance", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "runs"))
    args = ap.parse_args(argv)

    cfg = load_config()
    run_dir = Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run = RunSession(run_dir, "Agentic Metamorphic Testing: full pipeline run",
                     "Generate MRs with Qwen, check and cluster them, then select and run them on VisDrone photos with a contextual bandit.",
                     meta={"seed": args.seed, "walkthrough steps": args.walk_steps, "evaluation steps": args.eval_steps, "photos sampled": args.n_images, "reward": "simulated"})
    S = SimpleNamespace()
    try:
        with run:
            stage_setup(run, S, cfg, args)
            stage_knowledge(run, S, cfg)
            stage_rag(run, S, cfg, run_dir)
            stage_generation(run, S, cfg, args, run_dir)
            stage_clustering(run, S)
            stage_pool(run, S)
            stage_photos(run, S, cfg, args)
            stage_walkthrough(run, S, cfg, args, run_dir)
            stage_evaluation(run, S, cfg, args, run_dir)
            run.phase("10. Final results", "The numbers and charts behind the run. They are repeated in full at the end of this page, under 'Final results'.")
            build_results(run, S, args)
            (run_dir / "results.json").write_text(json.dumps({"summaries": S.summaries, "generation": S.generated.stats}, indent=2), encoding="utf-8")
    except Exception as e:  # noqa: BLE001 - the report already contains the traceback
        print(f"\nThe run stopped: {type(e).__name__}: {e}")
        print(f"Report with everything up to the failure: {run.report_path}")
        return 1
    print("\nRun", run.status)
    print("Report:", run.report_path)
    for mode, s in S.summaries.items():
        print(f"  {mode:7} mean reward {s['mean_reward']:.3f}  total regret {s['total_regret']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
