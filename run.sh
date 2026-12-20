#!/bin/bash
# Reproduce the submitted ogbn-arxiv result from nothing. Every step resumes if it is rerun.
set -eu
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p data runs/final
python test_revgat.py

python - <<'PY'
from huggingface_hub import HfApi
pins = {"Qwen/Qwen3-Embedding-4B": "5cf2132abc99cad020ac570b19d031efec650f2b",
        "Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"}
for name, pin in pins.items():
    if HfApi().model_info(name).sha != pin:
        raise SystemExit(f"{name} has changed since this entry was made at revision {pin}, results may differ")
PY

python embed.py data Qwen/Qwen3-Embedding-4B data/qwen3-4b --batch 32 --half
python finetune.py data Qwen/Qwen3-Embedding-0.6B data/qwen3-0.6b-lora

python revgat.py data runs/final/e5 --view simteg/ogbn-arxiv/e5-large
python revgat.py data runs/final/roberta --view simteg/ogbn-arxiv/all-roberta-large-v1
python revgat.py data runs/final/tape-e5 --view simteg/ogbn-arxiv-tape/e5-large
python revgat.py data runs/final/tape-roberta --view simteg/ogbn-arxiv-tape/all-roberta-large-v1
python revgat.py data runs/final/gpt --view gpt
python revgat.py data runs/final/qwen3-4b --view data/qwen3-4b/x_embs.pt
python revgat.py data runs/final/qwen3-0.6b-lora --view data/qwen3-0.6b-lora/x_embs.pt

python decide.py
