# Report update guide

1. Record the exact demonstrated revision and commands. Update the module matrix, Chapter 7 and the current traceability table together. Retain the historical iteration and requirement identifiers.
2. For a completed requirement, archive fixtures or run IDs, exact commands, expected and actual outputs, device/configuration and restrictions. Refresh its approved acceptance check and test case.
3. Run `python -m unittest discover -s tests -v` from the repo root in the appropriate environment. Capture the exact revision and dependency versions. Mark mocks, isolated checks and real model runs explicitly.
4. Use the experiment registry to freeze splits, budgets and seeds. Attach result files and plots and report dropped/invalid cases separately. Update the diagrams when runtime entry points or contracts change.
5. Close TODO IDs in both the relevant chapters and the register. Confirm panel feedback, attribution, disclosures and approvals. Refresh the abstract and executive summary after evidence freeze.
6. Build from `docs/report` with `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`. Check the final log for undefined citations/references, overflow and package warnings, then inspect the PDF. Switch `\reportdrafttrue` only after reviewing open items. Set final month/year and confirm signatures with the team.

## Cached deterministic replay

Where the saved local fixtures and configured VisDrone images are available, copy the candidate and selection into a temporary output directory. This exercises generation of the follow-up image and labels from a saved selection and leaves the original evidence intact.

```bash
artifact=outputs/mr_generation/verification-E9Ylft/cached-edit
replay_dir=$(mktemp -d)
cp "$artifact/candidates.jsonl" "$artifact/candidates.selection-I1.jsonl" "$replay_dir/"
REPOFYP_OLLAMA_HOST=http://127.0.0.1:1 python main.py \
  --select --execute-code --iteration 1 --limit 1 \
  --output "$replay_dir/candidates.jsonl"
```

The audit ran this with the CPU test environment and obtained one executed code edit, zero errors, and a new follow-up image and label file. The unusable loopback Ollama endpoint helps verify that the cached replay does not invoke a model. This command relies on the cached pool/selection digest and the matching source assets.
