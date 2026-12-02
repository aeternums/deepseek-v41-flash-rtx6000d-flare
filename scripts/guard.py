#!/usr/bin/env python3
"""Monitor only this recipe's four GPUs and its two named containers."""
import csv
import datetime
import io
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
INCIDENT = ROOT / 'work/thermal-stop.json'
CONTAINERS = ('ds41-flare', 'ds41-flare-export')


def reason(temperatures, available_gib, hot_samples):
    if max(temperatures) >= 85:
        return 'GPU at or above 85C'
    if hot_samples >= 3:
        return 'GPU at or above 83C for three samples'
    if available_gib < 64:
        return 'Host available RAM below 64GiB'
    return None


def monitor():
    failures = hot_samples = 0
    while True:
        readings = {}
        try:
            raw = subprocess.check_output([
                'nvidia-smi', '-i', '0,1,2,3',
                '--query-gpu=index,temperature.gpu', '--format=csv,noheader,nounits'
            ], text=True, timeout=10)
            rows = list(csv.reader(io.StringIO(raw)))
            assert len(rows) == 4 and {int(r[0]) for r in rows} == {0, 1, 2, 3}
            temps = [int(r[1]) for r in rows]
            available = next(int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines()
                             if l.startswith('MemAvailable:')) / 1048576
            hot_samples = hot_samples + 1 if max(temps) >= 83 else 0
            readings = dict(temperatures=temps, available_gib=available)
            why = reason(temps, available, hot_samples)
            failures = 0
        except Exception as exc:
            failures += 1
            why = f'Telemetry failed three times: {exc}' if failures >= 3 else None
        if why or INCIDENT.exists():
            if why and not INCIDENT.exists():
                INCIDENT.parent.mkdir(parents=True, exist_ok=True)
                temporary = INCIDENT.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(reason=why, readings=readings,
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), indent=2))
                temporary.replace(INCIDENT)
                print(INCIDENT.read_text(), flush=True)
            for name in CONTAINERS:
                present = subprocess.run(['docker', 'inspect', name], capture_output=True, timeout=10)
                if present.returncode == 0:
                    try:
                        subprocess.run(['docker', 'stop', '--time', '15', name], check=True, timeout=40)
                    except subprocess.SubprocessError as exc:
                        print(f'Stop failed for {name}; will retry: {exc}', flush=True)
        time.sleep(4)


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        assert reason([31, 32, 30, 31], 400, 0) is None
        assert reason([31, 32, 30, 85], 400, 1)
        assert reason([83, 82, 80, 81], 400, 3)
        assert reason([31, 32, 30, 31], 63, 0)
        assert reason([83, 32, 30, 31], 400, 2) is None
        print('GUARD_POLICY_SELF_TEST_PASSED')
    else:
        monitor()
