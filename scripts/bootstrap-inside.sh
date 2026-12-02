#!/usr/bin/env bash
set -euo pipefail
umask 077
test "$(python3 -c 'import sys;print("%s.%s"%sys.version_info[:2])')" = 3.12
fetch() {
  local path=$1 url=$2 commit=$3
  if ! test -d "$path/.git"; then
    git init -q "$path"
    git -C "$path" remote add origin "$url"
    git -C "$path" fetch --depth 1 origin "$commit"
    git -C "$path" checkout --detach FETCH_HEAD
  fi
  test "$(git -C "$path" rev-parse HEAD)" = "$commit"
}
fetch /work/recipes https://github.com/local-inference-lab/hyperflare-recipes.git 18c9055ed5d9871373c366d8c2b8e9f3070d5f3c
fetch /work/flashinfer https://github.com/local-inference-lab/flashinfer.git 86c9f67a2d75cf0f7af9707526bc8311829dcc01
git -C /work/flashinfer submodule update --init --recursive
cmp /work/recipes/uv.lock /repo/locks/recipes-uv.lock
if git -C /work/flashinfer apply --reverse --check /repo/patches/flashinfer-pr191.patch 2>/dev/null; then
  echo 'PR191 patch already applied'
else
  git -C /work/flashinfer diff --exit-code
  git -C /work/flashinfer apply --check /repo/patches/flashinfer-pr191.patch
  git -C /work/flashinfer apply /repo/patches/flashinfer-pr191.patch
fi
cd /work/recipes
uv sync --locked --extra test --python /usr/bin/python3
git diff --exit-code -- pyproject.toml uv.lock
PYTHONPATH=/work/flashinfer:/work/flashinfer/flashinfer/experimental .venv/bin/python - <<'PY'
from pathlib import Path
import torch
from ignition import runtime_patches
assert torch.__version__ == '2.14.1+cu132', torch.__version__
runtime_patches.apply()
import flashinfer, b12x
from b12x._lib.quant.csf_inline import CsfInlineReader
from b12x.moe.fused_moe._tuning import TUNING
assert Path(b12x.__file__).is_relative_to('/work/flashinfer')
assert Path(flashinfer.__file__).is_relative_to('/work/flashinfer')
assert hasattr(CsfInlineReader, 'stage_compact_1bit')
assert TUNING.candidate_contract_version == 75
print('CPU_IMPORT_PASSED; no GPU export has run')
PY
cat > /work/export-config.toml <<'TOML'
[paths]
core_cache = "/work/core-cache"
kernel_cache = "/work/kernel-cache"
hub_cache = "/work/hub"
cuda = "/usr/local/cuda"
[memory]
reserve = "2G"
[preparation]
compile_workers = 16
autotune_effort = "off"
TOML
