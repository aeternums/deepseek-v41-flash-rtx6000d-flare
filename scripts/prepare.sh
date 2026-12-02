#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work
docker build -f Dockerfile.builder -t ds41-flare-builder:pinned .
# CPU-only dependency preparation; no GPU is exposed here.
docker run --rm --memory 64g --memory-swap 64g \
  -v "$PWD:/repo:ro" -v "$PWD/work:/work" \
  ds41-flare-builder:pinned /repo/scripts/bootstrap-inside.sh
