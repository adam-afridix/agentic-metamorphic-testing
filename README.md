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
