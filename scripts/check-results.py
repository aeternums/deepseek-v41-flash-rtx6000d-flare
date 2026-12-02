#!/usr/bin/env python3
"""Recompute published code/PP numbers from timing records, without a GPU or API."""
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1] / 'evidence'
table = json.loads((ROOT / 'code/results.json').read_text())
for item in table:
    c = item['concurrency']
    rows = json.loads((ROOT / f'code/c{c}-timing.json').read_text())
    assert len(rows) == 5
    for row in rows:
        streams = row['decode']
        start = max(s['arrivals'][0][0] for s in streams)
        end = min(s['arrivals'][-1][0] for s in streams)
        gaps = []
        for stream in streams:
            times = [at for at, _ in stream['arrivals'] if start <= at <= end]
            gaps.extend(b-a for a, b in zip(times, times[1:]))
        edge = statistics.median(gaps) / 2
        def tokens_at(stream, at):
            return max((n for t, n in stream['arrivals'] if t <= at), default=0)
        tokens = [tokens_at(s, end+edge)-tokens_at(s, start+edge) for s in streams]
        assert tokens == row['window']['tokens']
        assert math.isclose(end-start, row['window']['seconds'], abs_tol=1e-10)
    rates = [n / row['window']['seconds'] for row in rows for n in row['window']['tokens']]
    tg = (statistics.median(rates) if c == 1 else
          sum(sum(row['window']['tokens']) for row in rows) / sum(row['window']['seconds'] for row in rows))
    pp = sum(s['prompt_tokens']-s['cached_tokens'] for row in rows for s in row['prefill']) / sum(
        max(s['arrivals'][0][0]-s['started'] for s in row['prefill']) for row in rows)
    cells = dict(zip(item['columns'], item['cells']))
    assert round(tg) == int(cells['TG p50' if c == 1 else 'TG total'].replace(',', ''))
    assert round(pp) == int(cells['PP total'].replace(',', ''))
    totals = {key: sum(row['counter_delta'][key] for row in rows) for key in item['counters']}
    assert totals == item['counters']
    assert math.isclose(totals['accepted_drafts']/totals['verification_drafts'], item['acceptance'])
    print(f'C{c}: decode={tg:.2f}, effective-prefill={pp:.2f} tok/s')
for case in json.loads((ROOT/'prefill-matrix-result.json').read_text())['cases']:
    expected = sum(row['prompt_tokens']-row['cached_tokens'] for row in case['rows']) / case['wall_seconds']
    assert math.isclose(expected, case['client_prefill_tps'])
quality = json.loads((ROOT/'gsm8k-summary.json').read_text())
assert quality['correct'] == 1279 and quality['n'] == 1319 and quality['truncated'] == 0
capacity = json.loads((ROOT/'capacity/capacity-pressure-result.json').read_text())
assert capacity['allocated_kv_tokens'] == 9437184
assert capacity['fully_overlapped'] and capacity['highres_fully_overlapped']
assert all(x['cached_tokens'] >= 1000000 and x['retrieval_match'] for x in capacity['long_requests'])
print('PUBLISHED_RESULTS_RECALCULATED; no model request sent')
