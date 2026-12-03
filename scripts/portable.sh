#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$project_root"
runtime_dir="$project_root/.runtime"
python_dir="$runtime_dir/python-3.10.22"
python_bin="$python_dir/bin/python3.10"
ollama_dir="$runtime_dir/ollama"
ollama_bin="$ollama_dir/bin/ollama"

export PIP_CACHE_DIR="$runtime_dir/cache/pip"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME="$project_root/models/hf-home"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export TORCH_HOME="$runtime_dir/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$runtime_dir/cache/torchinductor"
export OLLAMA_MODELS="$project_root/models/ollama"
export OLLAMA_HOST="127.0.0.1:11445"
export OLLAMA_NO_CLOUD=1
export REPOFYP_OLLAMA_HOST="http://$OLLAMA_HOST"

usage() {
    cat <<'EOF'
Usage: bash scripts/portable.sh <command> [arguments]
  setup     Install the Linux Python, CUDA packages and Ollama inside .runtime
  python    Run the project's Python directly, for example -m unittest discover -s tests
  hf        Use Hugging Face CLI through the portable Python
  ollama    Run an Ollama command with the repository's model store
  run       Run main.py with a private local Ollama server
EOF
}

download_archive() {
    local url="$1" archive="$2"
    if [[ ! -s "$archive" ]]; then
        curl --fail --location --show-error --retry 2 --connect-timeout 15 \
            --speed-time 45 --speed-limit 1024 -C - -o "$archive.part" "$url"
        mv -- "$archive.part" "$archive"
    fi
}

setup() {
    if [[ "$(uname -m)" != x86_64 ]]; then
        printf 'The portable CUDA environment requires x86-64 Linux or WSL2.\n' >&2
        return 1
    fi
    mkdir -p "$python_dir" "$runtime_dir/downloads" "$ollama_dir" "$HF_HOME" "$OLLAMA_MODELS"
    if [[ ! -f "$python_dir/.unpacked" ]]; then
        python_archive="$runtime_dir/downloads/cpython-3.10.22-linux-amd64.tar.gz"
        download_archive 'https://github.com/astral-sh/python-build-standalone/releases/download/20261009/cpython-3.10.22%2B20261009-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz' "$python_archive"
        tar -xzf "$python_archive" -C "$python_dir" --strip-components=1 --exclude='python/share/terminfo'
        "$python_bin" --version
        touch "$python_dir/.unpacked"
    fi
    if ! "$python_bin" -m pip --version >/dev/null 2>&1; then
        "$python_bin" -m ensurepip
    fi
    "$python_bin" scripts/download_portable_cuda.py
    "$python_bin" -m pip install --no-compile "$runtime_dir/downloads/cuda-wheels/"*.whl \
        --index-url https://download.pytorch.org/whl/cu126
    "$python_bin" -m pip install -r requirements.txt 'transformers==4.57.6' \
        'diffusers==0.36.0' 'accelerate>=1.4,<2' 'bitsandbytes>=0.48,<1' sentencepiece zstandard
    "$python_bin" -m pip install 'natten==0.17.5+torch260cu126' --no-deps -f https://whl.natten.org
    "$python_bin" -m pip check

    if [[ ! -f "$ollama_dir/.unpacked" ]]; then
        ollama_archive="$runtime_dir/downloads/ollama-linux-amd64.tar.zst"
        download_archive 'https://github.com/ollama/ollama/releases/download/v0.40.19/ollama-linux-amd64.tar.zst' "$ollama_archive"
        "$python_bin" -c 'import shutil, sys, zstandard
with open(sys.argv[1], "rb") as archive, zstandard.ZstdDecompressor().stream_reader(archive) as stream:
    shutil.copyfileobj(stream, sys.stdout.buffer)' "$ollama_archive" | tar -xf - -C "$ollama_dir"
        "$ollama_bin" --version
        touch "$ollama_dir/.unpacked"
    fi
    touch "$runtime_dir/.ready"
    printf 'Portable environment is ready in %s\n' "$runtime_dir"
}

start_ollama() {
    if curl --silent --max-time 2 "$REPOFYP_OLLAMA_HOST/api/tags" >/dev/null; then
        printf 'Port %s is in use. Stop the other server on this port before starting this launcher.\n' "$OLLAMA_HOST" >&2
        return 1
    fi
    "$ollama_bin" serve >"$runtime_dir/ollama.log" 2>&1 &
    local server_pid=$!
    trap "kill $server_pid 2>/dev/null || true; wait $server_pid 2>/dev/null || true" EXIT
    for ((attempt=0; attempt<60; attempt++)); do
        if ! kill -0 "$server_pid" 2>/dev/null; then
            tail -n 20 "$runtime_dir/ollama.log" >&2
            return 1
        fi
        if curl --fail --silent --max-time 2 "$REPOFYP_OLLAMA_HOST/api/tags" >/dev/null; then
            return 0
        fi
        sleep 0.5
    done
    printf 'Ollama did not start. See %s/ollama.log\n' "$runtime_dir" >&2
    return 1
}

command_name="${1:-help}"
case "$command_name" in
    help|-h|--help) usage ;;
    setup) setup ;;
    python|hf|ollama|run)
        shift
        if [[ ! -f "$runtime_dir/.ready" ]]; then
            printf 'Run the portable launcher with setup first.\n' >&2
            exit 1
        fi
        case "$command_name" in
            python) exec "$python_bin" "$@" ;;
            hf) exec "$python_bin" -c 'from huggingface_hub.cli.hf import main; main()' "$@" ;;
            ollama) start_ollama; "$ollama_bin" "$@" ;;
            run) start_ollama; "$python_bin" main.py "$@" ;;
        esac
        ;;
    *) usage >&2; exit 2 ;;
esac
