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

## Setup (Windows)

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
`yolov8n.pt` is trained on COCO, so detections are mapped to VisDrone class ids through `detector.coco_to_visdrone` in `config.yaml`.

## MR generation and clustering (Saim)

Needs Ollama running with the model pulled: `ollama pull qwen3:4b`. No extra Python packages beyond `requirements.txt`.

```powershell
python scripts/run_generate.py --n 6        # Qwen proposes MRs, validator/fixer checks them
python scripts/run_cluster.py --generated outputs/generated/accepted.json
```

Pipeline (`src/amt/generation`, `src/amt/clustering`):

1. `prompts.py` builds the prompt from the VisDrone knowledge, the list of transforms the executor supports, relation rules and existing MRs as templates. `--no-knowledge` / `--no-examples` reproduce the ablation in Canizares et al.
2. `generator.py` calls Qwen in JSON mode and parses the reply. Pipeline-owned fields (`mr_id`, `source`, `status`, `generator`) are always overwritten.
3. `validator.py` checks syntax, executability (the transform really runs, parameters stay in semantics-preserving ranges) and the frame condition (declared `affects_boxes` and `box_mapping` match what the transform does).
4. `fixer.py` sends validation errors back to Qwen. It stops when the MR passes, at `--max-fix` iterations, or when a fix does not improve things. MRs that still fail are written to `rejected.json` with their errors.
5. `clustering/signature.py` builds a token signature per MR and a weighted Jaccard similarity. `clustering/cluster.py` clusters MRs (agglomerative, average linkage), picks a predefined representative per cluster, and flags generated MRs that are at least 0.9 similar to an existing one.

Outputs land in `outputs/generated/` and `outputs/clustering/` (not tracked by git).

Limits to keep in mind: validation is static. It shows an MR is well formed and executable, not that it is a *good* MR for YOLO. Generated MRs can only use the transforms in `core/transforms.py`.
