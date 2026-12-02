import asyncio
from functools import partial
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import os

FIELDS = ('draft_rounds', 'verification_drafts', 'accepted_drafts', 'draft_steps')


def counter_delta(before, after):
    if before is None or after is None or not all(k in before and k in after for k in FIELDS):
        return None
    result = {key: after[key] - before[key] for key in FIELDS}
    assert all(isinstance(v, int) and v >= 0 for v in result.values()), result
    assert result['accepted_drafts'] <= result['verification_drafts'], result
    return result


if sys.argv[1:] == ['--self-test']:
    before = dict(draft_rounds=5, verification_drafts=20, accepted_drafts=10, draft_steps=28)
    after = dict(draft_rounds=8, verification_drafts=30, accepted_drafts=18, draft_steps=42)
    delta = counter_delta(before, after)
    assert delta == dict(draft_rounds=3, verification_drafts=10, accepted_drafts=8, draft_steps=14)
    assert counter_delta(None, after) is None and counter_delta({}, {}) is None
    for invalid in (dict(after, accepted_drafts=40), dict(after, draft_steps=1)):
        try:
            counter_delta(before, invalid)
        except AssertionError:
            pass
        else:
            raise AssertionError('Invalid or reset counters were accepted')
    print('METRIC_COUNTER_SELF_TEST_PASSED')
    raise SystemExit

from transformers import AutoTokenizer

# Keep the established prompt, sampling, window estimator, and output format.
spec = importlib.util.spec_from_file_location('gpu8_codebench', str(Path(__file__).with_name('controlled-upstream.py')))
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
spec.loader.exec_module(bench)
tokenizer = AutoTokenizer.from_pretrained(os.environ['MODEL_DIR'], local_files_only=True, trust_remote_code=False)
output = Path(sys.argv[1])
maximum = int(sys.argv[2])
base = sys.argv[3] if len(sys.argv)>3 else 'http://127.0.0.1:18021'
assert base in ('http://127.0.0.1:18020','http://127.0.0.1:18021')
assert maximum in (1, 16)
output.mkdir(exist_ok=False)


async def main():
    results = []
    async with bench.httpx.AsyncClient(base_url=base, timeout=None) as http:
        response = await http.get('/v1/models')
        model = response.raise_for_status().json()['data'][0]['id']
        async def snapshot():
            observation = await http.get('/metrics?format=json')
            if observation.status_code != 200:
                return None
            try:
                value = observation.json()
            except ValueError:
                return None
            return value if all(key in value for key in FIELDS) else None

        observation = await snapshot()
        if observation is not None:
            (output / 'metrics-initial.json').write_text(json.dumps(observation, indent=2))
        (output / 'metrics-availability.json').write_text(json.dumps(dict(
            json_counters_available=observation is not None,
            allocated_kv_tokens=None if observation is None else observation.get('total_pages',0)*observation.get('page_tokens',0),
            verification_acceptance_definition='accepted_drafts / verification_drafts',
            draft_steps_note='batched graph depth counter; not a request-token denominator')))
        send = partial(bench.stream, http, model, temperature=1.0, top_p=1.0, thinking=0)
        print(bench.aligned(bench.COLUMNS), flush=True)
        for concurrency in (1, 4, 8, 16):
            if concurrency > maximum:
                continue
            counter = itertools.count()

            def prompt():
                nonce = hashlib.sha256(f"{os.environ.get('BENCH_NAMESPACE','fresh-run')}:t1-c{concurrency}:{next(counter)}".encode()).hexdigest()[:16]
                guess = max(1, round(2048 * 3.6 / (len(bench.CODE_TASK) + 2)))
                measured = len(tokenizer.encode(bench.coding_prompt(nonce, guess), add_special_tokens=False))
                return bench.coding_prompt(nonce, max(1, round(guess * 2048 / measured)))

            rounds, raw = [], []
            for repeat in range(5):
                await bench.cool(70)
                prompts = [prompt() for _ in range(concurrency)]
                prefill = await asyncio.gather(*(send(prompt=p, max_tokens=1) for p in prompts))
                assert all(0 <= p.cached_tokens <= 32 for p in prefill), prefill
                before = await snapshot()
                metric = await http.get('/metrics')
                (output / f'c{concurrency}-r{repeat}-before.prom').write_text(metric.text)
                decoded = await asyncio.gather(*(send(prompt=p, max_tokens=2048) for p in prompts))
                after = await snapshot()
                metric = await http.get('/metrics')
                (output / f'c{concurrency}-r{repeat}-after.prom').write_text(metric.text)
                delta = counter_delta(before, after)
                # Shared template hits are bounded and excluded from fresh-input PP.
                fresh = tuple(p.model_copy(update={'prompt_tokens': p.prompt_tokens - p.cached_tokens})
                              for p in prefill)
                counters = bench.Spec() if delta is None else bench.Spec(
                    drafts=delta['draft_rounds'], draft_tokens=delta['verification_drafts'],
                    accepted=delta['accepted_drafts'])
                measured = bench.Round(prefill=fresh, window=bench.decode_window(decoded), spec=counters)
                rounds.append(measured)
                raw.append(dict(repeat=repeat, prefill=[p.model_dump() for p in prefill],
                                decode=[p.model_dump() for p in decoded], window=measured.window.model_dump(),
                                before=before, after=after, counter_delta=delta))
                (output / f'c{concurrency}-raw.json').write_text(json.dumps(raw, indent=2))
            cells = bench.row(concurrency, rounds)
            print(bench.aligned(cells), flush=True)
            available = all(item['counter_delta'] is not None for item in raw)
            totals = {key:sum(item['counter_delta'][key] for item in raw) for key in FIELDS} if available else {}
            acceptance = totals['accepted_drafts']/totals['verification_drafts'] if totals.get('verification_drafts') else None
            accepted_per_batched_step = totals['accepted_drafts']/totals['draft_steps'] if totals.get('draft_steps') else None
            results.append(dict(concurrency=concurrency, columns=bench.COLUMNS, cells=cells,
                                acceptance=acceptance, accepted_tokens_per_batched_draft_step=accepted_per_batched_step, counters=totals,
                                calibration='local official tokenizer; /tokenize not required',
                                prefill_metric='fresh input excludes actual shared template cache tokens'))
            (output / 'results.json').write_text(json.dumps(results, indent=2))


asyncio.run(main())
