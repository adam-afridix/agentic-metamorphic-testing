#!/usr/bin/env bash
# Metamorph model setup. Usage:
#   ./setup_models.sh ollama   # start the server and pull LLM/VLM/embedding models
#   ./setup_models.sh hf       # download Hugging Face models (needs internet)
#   ./setup_models.sh all
set -euo pipefail

REPO="$HOME/Desktop/REPOfyp"
export OLLAMA_MODELS="$REPO/models/ollama"
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=2
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0

do_ollama() {
  if ! curl -s localhost:11434 >/dev/null; then
    echo "Starting ollama serve (models in $OLLAMA_MODELS)"
    nohup ollama serve > "$REPO/ollama.log" 2>&1 &
    sleep 5
  fi
  # pulls resume if a previous download was interrupted
  ollama pull qwen3-vl:8b
  ollama pull gemma3:12b-it-qat
  ollama pull qwen3-embedding:0.6b
  # optional fallback LLM:
  # ollama pull qwen3.5:9b
  ollama list
}

do_hf() {
  pip install -U "huggingface_hub[cli]" --break-system-packages 2>/dev/null || pip install -U "huggingface_hub[cli]"
  D="$REPO/models/hf"
  mkdir -p "$D"
  # FLUX.1-Fill-dev is gated: accept the licence on its HF page, then run `huggingface-cli login`
  for id in \
    black-forest-labs/FLUX.1-Fill-dev \
    JunhaoZhuang/PowerPaint-v2-1 \
    timbrooks/instruct-pix2pix \
    facebook/sam2.1-hiera-large \
    shi-labs/oneformer_ade20k_swin_large \
    google/siglip2-so400m-patch14-384 \
    google/owlv2-base-patch16-ensemble
  do
    huggingface-cli download "$id" --local-dir "$D/$(basename "$id")"
  done
}

case "${1:-all}" in
  ollama) do_ollama ;;
  hf)     do_hf ;;
  all)    do_ollama; do_hf ;;
  *) echo "usage: $0 {ollama|hf|all}"; exit 1 ;;
esac

# Quick check: watch VRAM while a model is loaded
#   watch -n1 nvidia-smi
