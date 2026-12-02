#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test -n "${MODEL_DIR:-}" && test -d "$MODEL_DIR"
test -s work/export-config.toml
test ! -e work/thermal-stop.json
systemctl is-active --quiet ds41-flare-guard.service
python3 scripts/check-idle.py
mkdir -p work
# An existing container is retained for inspection; do not remove it automatically.
docker create --name ds41-flare-export --init --network none \
  --gpus '"device=0,1,2,3"' --cpuset-cpus 0-31 --cpuset-mems 0 \
  --memory 320g --memory-swap 320g --shm-size 16g \
  --ulimit memlock=274877906944:274877906944 --security-opt seccomp=unconfined \
  -v "$PWD:/repo:ro" -v "$PWD/work:/work" -v "$MODEL_DIR:/checkpoint:ro" \
  ds41-flare-builder:pinned /repo/scripts/export-inside.sh >/dev/null
docker start -a ds41-flare-export 2>&1 | tee work/export.log
test "$(docker inspect -f '{{.State.ExitCode}}' ds41-flare-export)" = 0
test ! -e work/thermal-stop.json
python3 scripts/make-env.py
