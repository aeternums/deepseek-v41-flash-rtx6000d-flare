import csv
import io
import subprocess

raw = subprocess.check_output([
    'nvidia-smi', '-i', '0,1,2,3',
    '--query-gpu=index,memory.used,temperature.gpu', '--format=csv,noheader,nounits'
], text=True)
rows = list(csv.reader(io.StringIO(raw)))
assert len(rows) == 4 and {int(r[0]) for r in rows} == {0, 1, 2, 3}
assert all(int(r[1]) < 512 and int(r[2]) < 70 for r in rows), rows
print('GPU0-3 idle and below 70C')
