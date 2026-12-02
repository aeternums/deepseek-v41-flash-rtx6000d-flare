import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import runpy
import statistics
import sys
import threading
import time
import urllib.request

BASE = sys.argv[1]
assert BASE in ("http://127.0.0.1:18020", "http://127.0.0.1:18021"), "Use the selected dedicated test endpoint"
with urllib.request.urlopen(BASE+"/v1/models",timeout=5) as response:MODEL=json.load(response)["data"][0]["id"]
COUNT, INTERVAL, DELAY = 180, 1.0, 12.0
HELPERS = runpy.run_path(str(Path(__file__).with_name("stress-helper.py")))
START = time.monotonic()
STOP = threading.Event()
WRITE_LOCK = threading.Lock()
SAMPLES = []


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def long_request():
    marker = "SUSTAINED-QOS-VERIFY"
    filler = " wool lantern harbor snow orchard fence blue meadow."
    prompt = (
        "Synthetic sustained mixed fixture 20261201. Read these records.\n"
        + filler * 57500
        + f"\nThe designated verification code is {marker}.\n"
        + filler * 57500
        + "\nFirst return the designated verification code exactly, then write a detailed "
        "10,000-word English implementation checklist for reliable payment webhooks."
    )
    payload = dict(
        model=MODEL, messages=[dict(role="user", content=prompt)],
        max_tokens=4096, temperature=1, stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
    )
    request = urllib.request.Request(
        BASE + "/v1/chat/completions", json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    began = time.monotonic()
    first = last = None
    prefix, usage = "", {}
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                assert not (delta.get("reasoning_content") or delta.get("reasoning"))
                if content := delta.get("content"):
                    last = time.monotonic()
                    if first is None:
                        first = last
                    if len(prefix) < 160:
                        prefix += content
    assert first and last > first and marker in prefix[:160], prefix
    assert 1000000 <= usage["prompt_tokens"] <= 1048576 - usage["completion_tokens"], usage
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    assert cached <= 32, usage
    return dict(
        prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
        cached_tokens=cached, retrieval_match=True, ttft=first - began,
        first=first - START, last=last - START,
        decode_tps=(usage["completion_tokens"] - 1) / (last - first),
    )


def short_request(index, planned, output):
    sent = time.monotonic()
    row = dict(index=index, planned=planned - START, sent=sent - START, lag=sent - planned)
    try:
        measured = HELPERS["run"](BASE, MODEL, 970000 + index)
        text = measured.pop("answer")
        row.update(measured)
        tail = text[-4096:]
        repeated = any(tail[-width:] * 4 == tail[-4 * width:]
                       for width in range(64, min(256, len(tail) // 4) + 1))
        topical = any(word in text.lower() for word in ("librar", "reservation", "booking"))
        row.update(content_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   content_preview=text[:400], content_tail=text[-160:],
                   topic_sanity=topical, repeated_suffix=repeated, ok=topical and not repeated)
    except Exception as error:
        row.update(ok=False, error=f"{type(error).__name__}: {error}")
    row["ended"] = time.monotonic() - START
    with WRITE_LOCK:
        output.write(json.dumps(row) + "\n")
        output.flush()
    return row


def collect_metrics():
    with Path("metrics.jsonl").open("x") as output:
        while not STOP.is_set():
            row={"seconds":time.monotonic()-START}
            try:
                with urllib.request.urlopen(BASE+"/metrics?format=json",timeout=3) as response:
                    snapshot=json.load(response)
                row.update(running=snapshot.get("active"),waiting=snapshot.get("pending"),snapshot=snapshot)
            except Exception as error:
                row["error"]=str(error)
            SAMPLES.append(row)
            output.write(json.dumps(row)+"\n");output.flush();STOP.wait(5)


def main():
    collector = threading.Thread(target=collect_metrics, daemon=True)
    collector.start()
    try:
        with Path("requests.jsonl").open("x") as output:
            with concurrent.futures.ThreadPoolExecutor(max_workers=193) as pool:
                long_future = pool.submit(long_request)
                futures = []
                for index in range(COUNT):
                    planned = START + DELAY + index * INTERVAL
                    time.sleep(max(0, planned - time.monotonic()))
                    futures.append(pool.submit(short_request, index, planned, output))
                rows = [future.result() for future in futures]
                long = long_future.result()
        good = [row for row in rows if row["ok"]]
        result = dict(
            status="passed" if len(good) == COUNT else "failed",
            offered_requests=COUNT, interval_seconds=INTERVAL,
            successful_requests=len(good), failed_requests=COUNT - len(good), long=long,
            arrival_lag_max=max(row["lag"] for row in rows),
            wall_seconds=max(long["last"], max(row["ended"] for row in rows)),
            metrics_samples=len(SAMPLES),
            max_waiting=max((row["waiting"] for row in SAMPLES if row.get("waiting") is not None), default=None),
            preemptions=None, metrics_backend="Flare JSON active/pending",
        )
        if good:
            response_times = [row["ended"] - row["sent"] for row in good]
            result.update(
                response_p50=statistics.median(response_times),
                response_p95=percentile(response_times, .95),
                ttft_p50=statistics.median(row["ttft"] for row in good),
                ttft_p95=percentile([row["ttft"] for row in good], .95),
                decode_tps_p50=statistics.median(row["decode_tps"] for row in good),
                output_tokens=sum(row["usage"]["completion_tokens"] for row in good),
                completed_before_long_first=sum(row["ended"] < long["first"] for row in good),
            )
        Path("result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        assert len(good) == COUNT, result
        assert result["arrival_lag_max"] < .5, "Offered traffic timing was not maintained"
        assert all(row["ended"] - row["sent"] >= row["ttft"] > 0 for row in good)
    finally:
        STOP.set()
        collector.join(timeout=5)


if __name__ == "__main__":
    main()
