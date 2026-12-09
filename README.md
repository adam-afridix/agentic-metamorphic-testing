# Agentic Metamorphic Testing for Computer Vision

BS AI FYP. This repo implements one slice of the framework:

- fixed VisDrone knowledge and an MR knowledge base
- YOLOv8n and the VisDrone test-dev set as inputs
- Qwen (Ollama) generating MR candidates
- MR clustering (development phase)
- a contextual bandit (LinUCB) for exploration and feedback
- Qwen selecting MRs, supported by RAG

Version 1 trains the bandit on a **simulated** reward. Results from it show learning in the simulator, not real fault discovery.

## Team and modules

| Member | Module |
|---|---|
| Adam Afridi | `core/`, `knowledge/`: config, schemas, VisDrone loader, YOLO wrapper, knowledge bases, transforms, executor |
| Saim Ali Abbasi | `generation/`, `clustering/`: Qwen client, prompts, validator, MR clustering |
| Hanzlah Hassan | `rag/`, `bandit/`, `selection/`: RAG, LinUCB, parameter policy, reward provider, Qwen selector |

## Run from the portable project drive

The complete local workflow uses x86-64 Ubuntu under WSL2 with an NVIDIA GPU.
Each Windows PC needs its own WSL2 distribution and compatible NVIDIA driver.
Set Ubuntu as the default WSL distribution. The launcher uses the folder where
it is saved, so the Windows drive letter can change when you move the drive.

From PowerShell in the project folder, run this once to populate `.runtime`
with Python, its dependencies, and Ollama:

```powershell
.\run-portable.ps1 setup
.\run-portable.ps1 python -m unittest discover -s tests
```

Use `.\run-portable.ps1 ollama pull MODEL` and `.\run-portable.ps1 hf download ...`
in place of the plain commands below when preparing the models. Ollama weights
stay under `models/ollama`. The standalone image checkpoints use their existing
paths under `models/`. Hugging Face sign-in for gated downloads is stored in
the current WSL user's home. Already downloaded checkpoints can be used without
signing in on another PC.

```powershell
.\run-portable.ps1 run --select --execute-code --segment --flux --instruct --validate-scenario --iteration 1 --limit 1
```

The launcher starts an Ollama server on loopback port 11445 while the command
runs. Keep the entire project folder together, including `.runtime`, `models`,
the dataset, and `outputs`. On another compatible PC with WSL2, run the launcher
from the moved folder. New JSONL artifact paths for files inside the project
are relative to the project root. Earlier OneFormer masks may be regenerated
once because mask cache keys now use image contents.

## Testing Workspace UI

Run the local workspace from the repository root:

```bash
python3 scripts/serve_ui.py
```

Open http://localhost:8765 for the upload home page. Choose a JPEG, PNG, or
WebP image and its VisDrone YOLO label file to configure a one-image run.
Use **Open workspace** to view and run the configured VisDrone dataset.
The workspace reads existing JSONL artifacts under
`outputs/mr_generation` and works as an artifact viewer on Python 3.10+
without installing model dependencies. For a native run, start Ollama and
launch the UI with the same Python environment you use for `main.py`.
For the portable WSL2 runtime, use `python3 scripts/serve_ui.py --portable`
inside the project folder in WSL after completing portable setup.

Use **New Run** to choose a pipeline preset and image limit, then check the
configured dataset, Ollama models, and relevant checkpoints before launch.
Use **Run History** to reopen saved runs, review their recorded outcomes,
open model traces, or reuse a saved preset and image limit. Workspace runs
save the configuration snapshot, run metadata, records, model traces, and
execution log under `outputs/mr_generation/workspace`. The pipeline view
highlights active stages using the model trace. **Case history** opens a saved
image pair, selected MR, validation records, and the YOLO verdict where
available. Use **Follow live** to return to the active image and **Model I/O**
to open the run's HTML trace. Image Journey opens saved visual outputs such
as segmentation, generated images, and detector overlays by default.
With PyYAML installed, the center displays
all models configured for the pipeline. Without PyYAML, it displays models
observed in the selected case's trace.

Open **Results** to compare baseline misses and objects lost after validated
edits. The failure map links each class and test condition to the corresponding
image pairs. Results update as YOLO comparisons finish. In a local workspace,
**Export cases** downloads selected originals or edited images with verified
YOLO labels, a findings CSV, or an evidence ZIP. Flip fallbacks appear as their
own test condition.

To view the workspace on another device on your Wi-Fi, add `--share-on`
with the host's Wi-Fi IPv4 address and subnet prefix. For example, run
`python scripts/serve_ui.py --port 8766 --share-on 192.168.1.25/24` on the
host, then open `http://192.168.1.25:8766` on the other device. Devices on
that subnet can view runs. Use the localhost URL on the host to start jobs.

## Setup (native Windows)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# CUDA build of torch (adjust the index URL to your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Not tracked by git, so place them in the repo root:

- `VisDrone2019-DET-test-dev/` (with `images/` and `annotations/`)
- `yolov8n.pt`

Run the tests:

```powershell
python -m pytest              # fast tests
python -m pytest -m slow      # also runs YOLO on real VisDrone images
```

## Dataset note

Annotation lines are `x,y,w,h,score,category,truncation,occlusion`. Category 0 is an ignored region and 11 is "others".
`yolov8n.pt` is trained on COCO. The current candidate-generation workflow uses VisDrone labels directly and does not load detector weights.

## MR generation and clustering (Saim)

### Per-image candidate generation (current implementation stage)

This entry point processes only the labeled `VisDrone2019-DET-test-dev` images,
one at a time, and saves validated MR candidates per image as JSONL. It only
generates candidates; it does not execute transformations, call FLUX, run YOLO,
or perform bandit selection.

`main.py` loads the dataset and references, loops over the images, and calls
each stage in `ollama_generation.py`. The model and runtime settings come from
`config.yaml`.

In vision mode, Qwen3-VL first
describes the image using the pixels and all YOLO labels in its annotation file.
It then uses that description and the full catalog index to select four MR
reference IDs. The code validates those IDs and passes the selected entries in
full to the generation prompt, along with the scene description, catalog rules,
MR structure, and domain knowledge. The output record includes the validated
candidates, the scene description, and the retrieved catalog IDs. Errors are
recorded per image and can be retried on a later run.

The default ensemble uses three text-only models through local Ollama:
Qwen3 8B Q8_0, Kimi Linear 48B A3B Instruct IQ2_S, and a text-only Gemma 3
12B Instruct Q6_K build. The runner calls them sequentially and asks Ollama to
release the vision model after retrieval and each generator after its proposal.
Each receives the same scene description, labels, and retrieved references as
text and proposes one MR. Qwen3-VL receives image pixels in the scene
description and retrieval steps.
The output records the model responsible for each candidate. A failed proposal
makes the image an error so accepted ensemble records always have three candidates.

```bash
ollama pull qwen3-vl:8b-instruct
ollama pull qwen3:8b-q8_0
ollama pull hf.co/bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF:IQ2_S
ollama pull hf.co/mradermacher/gemma-3-12b-it-text-only-GGUF:Q6_K
python main.py --limit 5
python main.py --strategy single --model qwen3:8b-q8_0 --limit 5
```

Use `--mode text` for annotation-only retrieval and generation. That mode skips
the scene-description request and uses the locally installed `qwen3:8b` model.
Pull that optional tag with `ollama pull qwen3:8b`.
The original `scripts/generate_test_image_mrs.py` command also runs this workflow.

Set `OLLAMA_NO_CLOUD=1` in the environment that launches the Ollama server
and restart the server to disable Ollama's cloud features. Inference uses
the local service and requires no provider keys.

Kimi Linear's IQ2_S weights are about 14 GB. A live run is needed to measure
peak VRAM at 32K context on the target GPU. If Ollama reports an unsupported
quantized KV cache for Kimi Linear, use its default `f16` cache setting.

Ensemble output defaults to `outputs/mr_generation/test-dev/qwen-kimi-gemma12b-candidates.jsonl`.
Single-model mode uses one text LLM, keeps its 3-5 candidate range, and writes
`text-candidates.jsonl` in the same directory. Successful image IDs are skipped
on subsequent runs. Use `--overwrite` to start a fresh output file. `--model`
selects single-model mode and overrides its text generator tag.

Requirements are listed in `requirements.txt`. Start Ollama before running.
The pipeline checks the local model list before processing images and prints
the `ollama pull` commands for any missing tags.

For a three-image smoke test on the Ubuntu GPU host, use an unused output
path and enable model input and output tracing:

```bash
python main.py --select --execute-code --segment --flux --instruct \
  --validate-all --propose-flux-boxes --test-detector --iteration 1 --limit 3 \
  --show-model-io --output outputs/mr_generation/smoke/candidates.jsonl
```

Use `--limit 2` for two images. Open the `index.html` path printed at startup
under `outputs/mr_generation/smoke/candidates.model-io/run-*/` in a browser.
Expand a call under its image ID to see the model name, inputs and outputs side
by side, with image previews, prompt messages, settings, responses, and errors.
Refresh the report during the run to see calls as they finish.

Each call links to its full JSON record and any saved artifacts. OneFormer
includes its segmentation label map, and YOLO includes predictions for the
source and follow-up images. Filenames in the JSON are relative to that file.

The selected MR determines which editor runs, and cached stages skip model
calls. Use a fresh candidate output filename for each demonstration run.
Diffusion pairs require approved follow-up labels before detector scoring can
finish. The earlier `--show-model-output` flag still enables the same trace.

### Select one MR per image

```powershell
ollama pull qwen3:14b-q8_0
python main.py --select --iteration 1 --limit 1
```

Selection runs after ensemble generation. Qwen3 14B uses an 8K context with the
scene description, compact annotation evidence, and the eligible candidates in
a reproducibly shuffled order. Candidate labels are anonymized. The selector
returns one label and a reason, or declines the entire pool.

The candidate JSONL is checkpointed before selection. The separate
`<candidate-output-stem>.selection-I1.jsonl` contains the decision, the original
candidate index, and the selected MR with its `MR-<image-stem>-I<iteration>` ID.
Re-running the same iteration retries failed decisions on the saved pool and
skips completed decisions for identical pools. Use a new iteration to judge the
same pools again. `--overwrite` regenerates the pools and replaces the decisions
for the specified iteration. Selection prepares a candidate for later execution.

### Prepare OneFormer masks for selected edits

The OneFormer stage uses the local COCO DiNAT-Large checkpoint configured under
`mr_generation.segmentation`. Use a Linux or WSL2 CUDA environment. The following
setup uses Python 3.10, PyTorch 2.6 with CUDA 12.6, and its matching NATTEN wheel.
Run these commands from the repository root in that environment with local Ollama
available at the configured loopback address for new generation and selection.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install 'natten==0.17.5+torch260cu126' -f https://whl.natten.org
hf download shi-labs/oneformer_coco_dinat_large config.json preprocessor_config.json pytorch_model.bin vocab.json merges.txt tokenizer_config.json special_tokens_map.json --local-dir models/oneformer_coco_dinat_large
hf download shi-labs/oneformer_demo coco_panoptic.json --repo-type dataset --local-dir models/oneformer_coco_dinat_large
python main.py --select --segment --iteration 1 --limit 1
```

OneFormer runs in FP32 on one image at a time and returns its weights to CPU
after inference so Ollama can use the GPU again. For a selected FLUX insertion,
semantic segmentation finds open patches on a configured surface, using existing
instances of the requested class to estimate the footprint. For removal,
replacement, or a local appearance change, instance segmentation matches the
target annotation using class and box overlap. Cases with insufficient evidence
are recorded as `needs_review`.

The `.segmentation.jsonl` file records the outcome for each selected FLUX edit,
including peak VRAM reserved by PyTorch when a CUDA mask is saved.
The adjacent `.masks` directory contains original-size PNGs named after the final
MR IDs. White pixels mark editable areas. The selected MR retains the FLUX text
prompt. Existing selection records can be reused to prepare missing masks.

### Apply FLUX Fill to a prepared mask

Use the local Diffusers snapshot of `black-forest-labs/FLUX.1-Fill-dev` at
`models/FLUX.1-Fill-dev` with a CUDA PyTorch environment. Install the optional
inference dependencies when the checkpoint is ready. Accept the FLUX terms on
Hugging Face and run `hf auth login` in the environment that will download the
files. The command below fetches about 34 GB of Diffusers files.

```bash
python -m pip install "diffusers==0.36.0" "accelerate>=1.4,<2" "bitsandbytes>=0.48,<1" sentencepiece protobuf
hf download black-forest-labs/FLUX.1-Fill-dev --revision 7326a96224b2513681b5d97281c83af967926bb6 --include "LICENSE.md" "model_index.json" "scheduler/*" "text_encoder/*" "text_encoder_2/*" "tokenizer/*" "tokenizer_2/*" "transformer/*" "vae/*" --local-dir models/FLUX.1-Fill-dev
python main.py --select --segment --flux --iteration 1 --limit 1
```

`--flux` reuses saved selections and ready OneFormer masks. The runtime loads
the files locally and uses the selected MR's prompt. The lab configuration uses
4-bit NF4 weights for the transformer and T5 encoder and releases the pipeline
when upstream models need the GPU. The `.flux.jsonl` records the settings and the
peak VRAM reserved by PyTorch during
loading and inference.

Ready masks keep their original image coordinates. FLUX edits a crop around the
mask at native pixel scale, then only the masked pixels are composited into the
full-size PNG. Outputs go in the adjacent `.edits` directory under the MR ID.
Successful edits can be reused when the source, mask, MR, and settings match.
An edited image has review pending until the requested change and its
follow-up annotations are verified.

### Execute code-based MRs

```bash
python main.py --select --execute-code --iteration 1 --limit 1
```

The runner applies selected `code_image` operations on the CPU. Flips, resize,
crop, rotation, and translation update the YOLO boxes with the image geometry.
Brightness, contrast, saturation, grayscale, blur, noise, and JPEG compression
preserve the labels. Gaussian noise uses a reproducible per-input seed. A saved
selection can be executed without running the LLMs again.

The output PNG and YOLO label file share a stem under the MR ID in the adjacent
`.code-edits` directory. The `.code.jsonl` log records both paths, the realized
annotation changes, and any review reasons. Review clipped objects whose labels
were excluded by the crop policy and images with reflected or replicated
borders before using them for detector scoring. Successful runs are reused when
the inputs and settings match and both files exist.

### Apply whole-image InstructPix2Pix edits

The `--instruct` stage uses a local Diffusers snapshot of
`timbrooks/instruct-pix2pix` at `models/instruct-pix2pix`.
Use CUDA PyTorch, Diffusers 0.36.0, and the compatible Transformers 4.x
environment described above. The default configuration loads the FP16 weights.

```bash
hf download timbrooks/instruct-pix2pix --include "*.fp16.safetensors" "*.json" "tokenizer/merges.txt" --local-dir models/instruct-pix2pix
python main.py --select --instruct --iteration 1 --limit 1
```

The stage reuses saved selections and sends the full image and
`parameters.instruction` to InstructPix2Pix. The configuration limits the
inference resolution and controls the seed, steps, and guidance scales. The
result is saved at source dimensions in the adjacent `.instruct-edits`
directory. The `.instruct.jsonl` log includes the original instruction, actual
inference size, settings, and CUDA memory measurements when available.

An appearance edit needs independent evidence that each original label still
matches a visible object. With automatic recovery enabled, the full pipeline
checks label positions with Grounding DINO and checks the scene with Qwen3-VL.

### Validate scenario alignment

```bash
python main.py --validate-scenario --iteration 1 --limit 5
```

This runs a local Qwen3-VL comparison of saved code and FLUX edits, plus
InstructPix2Pix edits where configured. Each request sends the original image first and the follow-up second,
with the MR parameters and FLUX mask bounds when relevant. Results are saved in
`.scenario-alignment.jsonl` as `pass`, `fail`, or `needs_review` with a reason.
The check compares the underlying scene. Whether the requested edit happened
and whether the follow-up labels are usable remain separate checks.

The model, context size, and image-size limit are in
`mr_generation.scenario_alignment`. Use `--output` if candidate generation used
a custom output path. You can also append `--validate-scenario` to an execution
command to validate after saving edits. Each pass uses its own `--limit`.
Existing decisions are reused for unchanged evidence and settings.

### Score diffusion edits with CLIP

Run this from the repository root after saving FLUX or InstructPix2Pix edits.

```bash
hf download openai/clip-vit-base-patch32 config.json preprocessor_config.json pytorch_model.bin merges.txt vocab.json tokenizer.json tokenizer_config.json special_tokens_map.json --local-dir models/clip-vit-base-patch32
python main.py --validate-clip --iteration 1 --limit 5
```

New diffusion MRs describe their visible states in `parameters.clip_before`
and `parameters.clip_after`. CLIP compares those descriptions against the
source and follow-up. For FLUX both images use the same crop around the mask.
The `.clip-validation.jsonl` file records the cosine similarity matrix,
embedding size, and the changes in the after score and after-versus-before
margin. Cases without descriptions require review. Set both thresholds under
`mr_generation.clip_validation` after calibrating them on reviewed examples.
With the default null thresholds, every scored case remains in review.

### Verify requested image manipulations

```bash
python main.py --verify-manipulation --iteration 1 --limit 5
```

This checks saved FLUX and InstructPix2Pix results with the local Qwen3-VL
configured under `mr_generation.manipulation_verification`. The first request
compares the two images and lists visible differences. The second request adds
the selected edit instruction and, for a masked edit, the available mask bounds
and target annotation. It checks the requested effect and classifies each change.

The `.manipulation-verification.jsonl` file records `pass`, `fail`, or
`needs_review`, with the observed changes, locations, and reasoning. Existing
decisions are reused when the evidence and configuration match. The command
can be combined with `--validate-scenario` and `--validate-clip`.

### Check MR logic and summarize validation

```bash
python main.py --validate-logical --iteration 1 --limit 5
python main.py --validate-all --iteration 1 --limit 5
```

Logical alignment runs on saved selections and can be run before image editing.
It adapts SelfCheckGPT's sampling principle to the selected MR. Local Qwen
independently samples consequences from Given and When, then compares the
claimed Then and expected annotations against each sample. Unanimous support
passes, unanimous contradiction fails, and disagreements require review.
The sampled consequences and individual comparisons are saved in
`.logical-alignment.jsonl`.

The combined run applies AutoMT's scenario, manipulation, and logical checks to
saved diffusion edits and records CLIP as supplementary semantic evidence. For
deterministic code edits it uses scenario and logical alignment. A required
check failure gives an overall failure. Missing or uncertain required checks
leave the case in review. Code edits also stay in review when the transform
flags the generated annotations or its annotation review result is missing.
See `.validation-summary.jsonl` for each verdict and any annotation review
reasons. Follow-up labels for diffusion edits have their own review before
detector scoring.

References: [AutoMT, RQ2](https://arxiv.org/html/2510.19438v1#S4.SS3.SSS2),
[DICE](https://arxiv.org/html/2505.20405#S3.SS2), and
[SelfCheckGPT](https://aclanthology.org/2023.emnlp-main.557/).

### Test validated pairs with the local detector

```powershell
python main.py --validate-all --test-detector --iteration 1 --limit 5
```

Use `--test-detector` by itself to reuse a saved validation summary. Regenerate
older summaries with `--validate-all` to bind the approval to the exact source,
follow-up, and selected MR. The selected edit is eligible when its validation
passed and its artifacts match that approval. Both images use the same local
checkpoint and inference settings from `mr_generation.detector_test`. Test results
and both prediction lists are written to `.detector-tests.jsonl` alongside the
saved selection.

For code edits, the test matches each image's predictions to its own annotations
by class and one-to-one IoU. An eligible object detected on the source is
expected at its transformed box in the follow-up. Objects cropped out or
clipped are outside this retention check. A missing source detection cannot
establish a regression. For diffusion edits, the detector still runs on the
approved pair. Its result stays `inconclusive` until independent follow-up
annotations are available. Video MRs require a sequence and an oracle for
tracking or temporal behavior.

When `horizontal_flip_fallback` is enabled, a full run uses the first
`--limit` dataset images as its test set, including when resuming. With
`automatic_recovery.enabled`, it retries weak OneFormer masks on up to two
target crops. It can trim small overlaps out of the edit mask to preserve
neighboring objects. Grounding DINO can corroborate a lower-IoU mask or supply a
unique target box for a last mask attempt. Insertions can try compatible terrain
and a smaller size observed in the source annotations. The pipeline records an
unverified attempt and continues automatically when it cannot substantiate an
edit. Uncertain validation checks receive one retry. The pipeline can use up to
three eligible MRs. After an image edit fails validation, FLUX, InstructPix2Pix,
and seeded noise edits can use up to three seeds for the same MR, including the
initial edit, before trying another candidate. A deterministic transform with
fixed parameters can only produce one distinct result. The pipeline keeps the
first conclusive YOLO verdict, including potential violations.

When these attempts yield no conclusive verdict, the pipeline uses a horizontal
flip with analytically mirrored boxes. The fallback passes when YOLO matches at
least one eligible label in each view and retains every eligible source match.
It fails when either view misses every eligible label or a source match is
lost. Images with no suitable labels remain inconclusive. The output records
the original test status, the route used for the verdict, and the match
evidence. Disable the flag to evaluate only the selected MRs.

When generating candidates for a full run, rotations and translations use a
constant border so the edit cannot copy objects at the edge. Crops keep labels
for visible portions of objects. The selector considers the full eligible pool
and uses the same selection criteria for code, FLUX, and InstructPix2Pix edits.

The COCO checkpoint maps the VisDrone `pedestrian` and `people` classes to
`person`, and `motor` to `motorcycle`. Tests use the broader detector class
for these matches.

### MR attempt memory

The workflow keeps a local `mr_memory.sqlite3` beside the candidate output.
The default path is `outputs/mr_generation/mr_memory.sqlite3`.
It stores each selected MR and edit attempt, original and follow-up image
paths, scene features, the four validation statuses and evidence, and the
separate YOLO verdict. Validation and detector runs update the attempt for the
exact saved image pair. Regeneration keeps earlier attempts and images,
including when the JSONL reports are replaced with `--overwrite`.

Every detector-evaluation preset in the local web workspace includes YOLO and
processes three images at a time. Candidate-generation-only does not produce
detector verdicts. Each verdict appears as soon as its comparison finishes, and
the next batch starts after the previous batch's results are in memory. Direct
CLI runs need `--validate-all --test-detector` to use this batched feedback
loop. The ensemble generators receive up to
four relevant attempt records by default and a short coverage summary of
conclusive detector tests. Flip fallbacks are counted separately. The three
generators rotate among following up on a failure, exploring an under-tested
condition, and proposing a comparison. Every goal permits every eligible edit
type. The selector sees up to two prior attempts per anonymous candidate,
matched by edit type, operation, and target class when the candidate specifies
one. Set `mr_generation.memory.enabled` to `false` in `config.yaml` to disable
memory or change `mr_generation.memory.history_limit` to tune retrieval.
Previously saved pairs enter memory when they are encountered by validation
or detector testing. JSONL reports remain available for detailed inspection.

### Propose FLUX annotation boxes with Grounding DINO

Download the local weights and processor files once from the project Python
environment:

```powershell
hf download IDEA-Research/grounding-dino-base --include "*.json" "vocab.txt" "model.safetensors" --local-dir models/grounding-dino-base
python main.py --validate-all --propose-flux-boxes --iteration 1 --limit 5
```

Run just `--propose-flux-boxes` if validation is already saved. The model
queries the MR class on a padded crop from the edited image and saves boxes
overlapping the FLUX mask to `.flux-box-proposals.jsonl`. A successful call
is marked `approved`, even when it finds zero boxes. Each proposal includes
full-image coordinates, confidence, and overlapping source IDs. Automatic
follow-up label verification runs separately. The default device uses CUDA when available. When combined with
editing, the entry point releases the diffusion pipelines before the proposal
stage.

The automatic verifier checks that pixels outside a FLUX mask are identical.
It carries over labels unaffected by the mask. Inside it, independent
localization and visual or segmentation checks verify affected objects.
Grounding DINO and OneFormer can verify a new object's box without using YOLO's
predictions. The verifier records its evidence and binds approved annotations
to the exact image pair before YOLO runs. Insufficient evidence sends the
pipeline to the next eligible attempt.

To supply externally verified annotations, use the matching
`.reviewed-follow-up.jsonl` file. Each approved row must contain `status:
approved`, `image_id`, `mr_id`, and the `detector_pair_sha256` from the
validation summary. Add an `annotations` list with each visible object's
`instance_ref`, VisDrone `class_name`, and normalized
`box_xywh_norm` (center x, center y, width, height). Keep the source reference
for retained objects and assign fresh references to additions or replacements.
Account for the remaining source objects with `removed_source_refs` for an
intentional removal or replacement and `excluded_source_refs` for reviewed
objects outside the scoring scope, such as an object made completely invisible.
Review or correct each proposed box before copying its annotation fields.
Confirm removals visually and check neighboring labels. An empty result means
Grounding DINO supplied no proposals. It does not establish that the object is
absent. After approval, run `--test-detector` with the same iteration.

The default checkpoint uses COCO classes. The test matches identical class
names first and uses configured aliases for known equivalents. The report lists
unmapped classes and untested edit targets. Use a VisDrone-trained checkpoint
for full VisDrone class coverage. A same-class replacement can test whether
the replacement is detected, while its instance identity stays inconclusive.
A `potential_violation` is a detector result to inspect at the configured
thresholds.

## MR selection (Hanzlah)

Needs `sentence-transformers` and `faiss-cpu` (in `requirements.txt`; they download `all-MiniLM-L6-v2`, about 90 MB, on first use). The bandit and the simulated-reward demo need no LLM; only `--modes hybrid` needs Ollama.

```powershell
python scripts/run_select.py                                   # LinUCB vs random baseline, 600 steps
python scripts/run_select.py --steps 1500 --param-policy thompson
python scripts/run_select.py --execute --steps 100             # also run each chosen MR with YOLOv8
python scripts/run_select.py --modes hybrid --steps 20         # LinUCB shortlist, Qwen + RAG picks
python scripts/run_select.py --generated outputs/generated/accepted.json   # add Saim's generated MRs
```

How a step works (`src/amt/bandit`, `src/amt/rag`, `src/amt/selection`):

1. `bandit/context.py`: YOLO detections on the source image give four features: large-vehicle presence, object-size distribution (small / large fractions, measured at the 640 px detector input size), border-object density and brightness. `context_from_annotations` computes the same from ground truth for debugging only.
2. `bandit/eligibility.py`: an MR is offered only if it is `validated`, the image satisfies its applicability conditions (those that can be evaluated from the context; unknown free-text conditions do not exclude it) and one of its target classes was detected.
3. `bandit/linucb.py`: disjoint LinUCB, one arm per eligible MR, plain NumPy.
4. `bandit/param_policy.py`: a separate discrete UCB1 or Thompson Sampling policy picks the parameter values from the MR's `param_space`.
5. `rag/`: FAISS index over the VisDrone knowledge and the MR knowledge base. In `hybrid` mode, `selection/selector.py` hands the bandit's shortlist, its estimates and the retrieved knowledge to Qwen, which chooses one MR. A bad or missing LLM answer falls back to the bandit's top MR.
6. `bandit/reward.py`: a `RewardProvider` scores the step. Version 1 uses `SimulatedRewardProvider` (context-dependent, noise seeded by seed and step). A provider based on real execution results can replace it without touching the bandit.
7. `selection/store.py` writes every step (MR, context, parameters, reward, seed, selector decision, execution result) to `steps.jsonl`, and the learned policy state to `state.json`. `--resume` continues a run exactly.

`selection/metrics.py` reports cumulative reward, cumulative regret, MR-selection frequency per context and convergence (average regret per step at or below `--tolerance` for every `--window`-step stretch from then on).

**Simulated rewards are not evidence of real faults.** The simulator is an assumed model of which MR is informative in which context. A bandit that learns it shows the learning machinery works; it does not show that the MRs it favours find faults in YOLOv8n.

## Run reports

Every run script writes an HTML report and a machine-readable log next to its outputs, with no extra flags:

| Script | Report |
|---|---|
| `python scripts/run_pipeline.py` | `outputs/runs/<timestamp>/report.html`: the whole system end to end |
| `python scripts/run_generate.py` | `outputs/generated/report.html` |
| `python scripts/run_cluster.py` | `outputs/clustering/report.html` |
| `python scripts/run_select.py` | `outputs/selection/report.html` (`--execute` adds before/after pictures) |

`run_pipeline.py` is the one to open first. It runs, in order: setup checks, knowledge, the RAG index, MR generation and repair with Qwen, clustering, the MR pool, photo features, a step-by-step hybrid walkthrough with real YOLO runs, and a bandit / hybrid / random comparison. Useful options: `--walk-steps`, `--eval-steps`, `--n-generate`, `--n-images`, `--seed`.

What the report contains (`src/amt/reporting`):

- **A chronological timeline.** Every event is numbered and time-stamped in the exact order it happened, each with what happened and why. Python warnings, library log messages and exceptions are captured in order, and the report is still written if the run crashes. Warnings and errors are filterable, and the navigation flags the stage they occurred in.
- **Every Qwen call**, with the full prompt, the reply, timing and any retry or failure (`LoggedLLM`).
- **Visual evidence.** For each real MR run: the original photo with YOLO's detections, the changed photo with agreement colouring (green found again, red missed, orange new), and VisDrone's real labels for reference. The executor is not modified: `trace_execution` runs it through a recording detector so the pictures show exactly what was compared.
- **Charts and tables** for regret, reward, best-MR rate, MR choice per kind of photo and MR similarity. Charts have hover tooltips and a table view, and the page has light and dark themes.
- One self-contained file (images are embedded), so it can be sent or archived as is.

Levels: *info* is a normal step, *success* a step that worked, *warning* something to be aware of (for example a rejected MR or a Qwen fallback), *error* a real failure. To add events from your own code:

```python
from amt.reporting import RunSession
with RunSession("outputs/my_run", "My run") as run:
    run.phase("Stage name", "what this stage is for")
    run.info("Something happened", "why it matters", facts={"n": 3})
```
