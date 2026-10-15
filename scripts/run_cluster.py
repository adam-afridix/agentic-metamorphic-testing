"""Cluster the MR knowledge base together with generated MRs (development phase).

Usage:
    python scripts/run_cluster.py                      # knowledge base only
    python scripts/run_cluster.py --generated outputs/generated/accepted.json
Writes outputs/clustering/report.json, plus report.html (the grouping and the similarity matrix) and events.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amt.clustering.cluster import DEFAULT_DISTANCE_THRESHOLD, cluster_mrs  # noqa: E402
from amt.core.schemas import MetamorphicRelation  # noqa: E402
from amt.knowledge.loaders import load_mr_knowledge_base  # noqa: E402
from amt.reporting import RunSession, Section  # noqa: E402
from amt.reporting import helpers as rh  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", default=None, help="accepted.json from run_generate.py")
    ap.add_argument("--threshold", type=float, default=DEFAULT_DISTANCE_THRESHOLD, help="max average distance inside a cluster")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "clustering"))
    args = ap.parse_args(argv)

    out = Path(args.out)
    run = RunSession(out, "MR clustering run", "Group similar MRs and find which groups only contain generated MRs.",
                     meta={"distance threshold": args.threshold, "generated file": args.generated or "none"})
    with run:
        run.phase("Load MRs", "The starter MR knowledge base, plus any generated MRs given with --generated.")
        mrs = load_mr_knowledge_base()
        run.info("Starter MRs loaded", f"{len(mrs)} MRs.", tables=[rh.mr_table(mrs)])
        if args.generated:
            raw = json.loads(Path(args.generated).read_text(encoding="utf-8"))
            generated = [MetamorphicRelation.model_validate(r) for r in raw]
            mrs += generated
            run.info("Generated MRs loaded", f"{len(generated)} MRs from {args.generated}.", tables=[rh.mr_table(generated)])
        run.phase("Clustering", "MRs are compared by what they do, the classes and conditions they target, and their tags; similar ones are grouped.")
        result = cluster_mrs(mrs, args.threshold)
        names = {m.mr_id: m.name for m in mrs}
        for c, members in result.clusters.items():
            tag = " [NEW AREA]" if c in result.novel_clusters else ""
            print(f"cluster {c}{tag}: representative {names[result.representatives[c]]}")
            for mid in members:
                print(f"    {mid} {names[mid]}")
        table, heat = rh.cluster_tables(result, names)
        run.success(f"{len(result.clusters)} groups found", f"{len(result.novel_clusters)} contain only generated MRs.", tables=[table])
        run.summary = {"MRs": len(mrs), "Groups": len(result.clusters), "New areas": len(result.novel_clusters)}
        run.section(Section("MR groups", tables=[table], charts=[heat]))
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(result.to_report(), indent=2), encoding="utf-8")
        run.info("Report data written", str(out / "report.json"))
        print(f"wrote {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
