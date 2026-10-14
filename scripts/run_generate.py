"""Generate MR candidates with Qwen, validate/fix them, and write the results.

Usage (from the repo root, Ollama running with qwen3:4b):
    python scripts/run_generate.py --n 6
Outputs go to outputs/generated/ (accepted.json, rejected.json, redundant.json, summary.json).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amt.core.config import load_config  # noqa: E402
from amt.generation.llm_client import OllamaClient  # noqa: E402
from amt.generation.pipeline import run_pipeline  # noqa: E402
from amt.knowledge.loaders import load_mr_knowledge_base, load_visdrone_knowledge  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=6, help="how many candidates to request in total")
    ap.add_argument("--per-call", type=int, default=3, help="candidates requested per LLM call")
    ap.add_argument("--examples", type=int, default=3, help="existing MRs shown as templates")
    ap.add_argument("--max-fix", type=int, default=3, help="max fixer iterations per candidate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--focus", default=None, help="optional theme, e.g. 'night scenes'")
    ap.add_argument("--no-knowledge", action="store_true", help="ablation: leave VisDrone knowledge out of the prompt")
    ap.add_argument("--no-examples", action="store_true", help="ablation: leave existing MRs out of the prompt")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "generated"))
    args = ap.parse_args(argv)

    cfg = load_config()
    overrides = {"model": args.model} if args.model else {}
    client = OllamaClient.from_config(cfg, **overrides)
    if not client.is_available():
        print(f"Ollama is not reachable at {client.host} or model '{client.model}' is not installed.", file=sys.stderr)
        print(f"Start Ollama and run: ollama pull {client.model}", file=sys.stderr)
        return 1

    result = run_pipeline(
        client, load_visdrone_knowledge(), load_mr_knowledge_base(),
        n_total=args.n, per_call=args.per_call, n_examples=args.examples, max_fix_iterations=args.max_fix,
        seed=args.seed, include_knowledge=not args.no_knowledge, include_examples=not args.no_examples,
        focus=args.focus, log=print,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dump = lambda mrs: [m.model_dump(exclude_none=True) for m in mrs]  # noqa: E731
    (out / "accepted.json").write_text(json.dumps(dump(result.accepted), indent=2), encoding="utf-8")
    (out / "rejected.json").write_text(json.dumps(result.rejected, indent=2), encoding="utf-8")
    (out / "redundant.json").write_text(
        json.dumps([{"mr": m.model_dump(exclude_none=True), "duplicate_of": d.duplicate_of, "similarity": d.similarity}
                    for m, d in result.redundant], indent=2),
        encoding="utf-8",
    )
    summary = {"model": client.model, "args": vars(args), **result.stats}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(result.stats))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
