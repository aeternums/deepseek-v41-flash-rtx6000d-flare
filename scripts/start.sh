#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test ! -e work/thermal-stop.json
systemctl is-active --quiet ds41-flare-guard.service
test -f .env
mkdir -p work/state
docker compose config -q
if test "$(docker inspect -f '{{.State.Running}}' ds41-flare 2>/dev/null || true)" != true; then
  python3 scripts/check-idle.py
  docker compose create deepseek
  docker update --cpuset-mems 0 ds41-flare >/dev/null
  docker compose start deepseek
fi
for attempt in $(seq 1 150); do
  if curl -fsS --max-time 3 http://127.0.0.1:18020/v1/models >/dev/null; then
    echo 'Flare model endpoint ready'; exit 0
  fi
  test "$(docker inspect -f '{{.State.Running}}' ds41-flare)" = true
  sleep 4
done
echo 'Startup timeout; inspect docker compose logs' >&2
exit 1
