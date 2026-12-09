# FYP-1 Final Report progress

## Version 2.1

The current report source describes the FYP-1 workflow at `4270f95`. The experimental chapter contains visibly marked sample values, all editable in [results-values.tex](../report/chapters/results-values.tex). See the [results handover](REPORT_UPDATE_GUIDE.md) for replacement and build instructions. The submission date and student signatures are filled on the submission copy.

## Version 2.0 audit record

The Version 2.0 working draft documents the code at **abae631** and preserves the mid-report PDF and the historical Iteration 1 record at **39923ad**. The new branch provides local test-image preparation and review, with an integration gap for the approved scored detector campaign.

- Drafted and ready for team review: Iteration 2 implementation, current workflow figure, current requirements traceability, testing evidence, user manual and conclusion.
- Evidence-dependent: front-matter approval, feedback actions, experimental results, individual contributions, scope completion and responsible-tool disclosure. Historical requirements, research, diagrams and appendices remain available for reference.
- Verified: 20 unit tests passed from the current tree using an isolated CPU environment. Existing artifacts include a cached rotation and scenario decision, plus three fresh-generation failures.
- Missing or unavailable: separate official mid-report template, dated mid-evaluation panel feedback, complete final meeting/ownership evidence, approved detector benchmark, measured quality-gate calibration and current scored campaign. The university class and supplied handbook were available.
- Blockers: incomplete portable Python tree in this checkout, fresh candidate failures in saved logs, and missing current MUT/reward entry points. No large dependencies or weights were downloaded and no application code was changed.
- Next actions: restore and demonstrate the detector pipeline, verify the evaluator runtime, run the controlled evaluations, then close submission/approval items. See the [action register](FINAL_REPORT_TODO.md).

## Build and verification

- Clean build succeeded with TeX Live 2026 using `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` from a staging copy of the report. The 172-page [compiled draft](../report/Metamorph_FYP1_Final_Report_v2.0.pdf) was inspected for chapter ordering and text extraction. No final undefined citations, cross-references or duplicate PDF destinations were reported.
- Remaining LaTeX messages cover legacy underline commands, float placement, underfull boxes and minor overflow in the inherited architecture and meeting layouts. A submission copy still needs visual review and signed front matter.
- Verified the local viewer home page and run-index responses, and replayed one cached deterministic edit through the CLI using an unavailable loopback Ollama endpoint. The CLI created a fresh follow-up image and label file. No model-backed setup or inference was attempted.
- The archive's 159-page mid-report PDF matched the local historical copy byte for byte. The compiled draft and the three report reference PDFs are included with the report.

The report was integrated after the branch advanced to `ac98c75`. Those five newer commits add CLIP, manipulation and logic checks, annotation review, and a detector-test route with Grounding DINO box proposals. Their integration and evidence were outside the report audit at `abae631` and need review in the next report update.
