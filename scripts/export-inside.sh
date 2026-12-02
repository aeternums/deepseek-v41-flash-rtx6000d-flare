#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTORCH_CUDA_ALLOC_CONF
export CUTE_DSL_ARCH=sm_120a TORCH_CUDA_ARCH_LIST=12.0a HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False
export PYTHONPATH=/work/flashinfer:/work/flashinfer/flashinfer/experimental
export LD_LIBRARY_PATH=/work/recipes/.venv/lib/python3.12/site-packages/torch/lib:/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export TORCHINDUCTOR_CACHE_DIR=/work/torchinductor-cache TRITON_CACHE_DIR=/work/triton-cache
export TORCH_EXTENSIONS_DIR=/work/torch-extensions CUDA_DEVICE_MAX_CONNECTIONS=32 OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID
cd /work/recipes
test "$(git rev-parse HEAD)" = 18c9055ed5d9871373c366d8c2b8e9f3070d5f3c
git diff --exit-code
exec .venv/bin/python -m hyperflare_recipes.cli export /checkpoint \
  --gpus 0,1,2,3 --max-concurrency 16 --prefill-chunk-size 4096 \
  --mtp-draft-tokens 7 --speculative-token-capacity 128 --speculative-graph-budget 64 \
  --image-concurrency 4 --expert-scale-compression csf --mla-compute-mode bf16 \
  --draft-head-quantization nvfp4 --markov-head-quantization fp8 \
  --vocabulary-parallel-sampling --autotune-effort off --compile-workers 16 \
  --config /work/export-config.toml
