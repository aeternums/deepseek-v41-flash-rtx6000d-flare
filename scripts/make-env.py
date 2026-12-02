import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
work = root / 'work'
lines = (work / 'export.log').read_text().splitlines()
entries = [line.removeprefix('Exported cache entry: ') for line in lines
           if line.startswith('Exported cache entry: ')]
assert len(entries) == 1, entries
entry = Path(entries[0])
relative = entry.relative_to('/work/core-cache') / 'model.safetensors'
assert (work / 'core-cache' / relative).is_file()
profiles = json.loads((work / 'development-publisher.json').read_text())
profile, = [p for p in profiles if p['namespace'] == 'local-development']
key = bytes(profile['public_key'])
assert len(key) == 32
fingerprint = hashlib.sha256(key).hexdigest()
target = root / '.env'
assert not target.exists(), 'Keep existing .env; review and move it before regenerating'
target.write_text(f'CORE_FILE={relative.as_posix()}\nPUBLISHER_FINGERPRINT={fingerprint}\n')
target.chmod(0o600)
print('Wrote local core path and public-key fingerprint to .env')
