import concurrent.futures,json,secrets,sys,time,urllib.request,urllib.error
from pathlib import Path
base=sys.argv[1]
def api(path,payload=None,timeout=480):
    request=urllib.request.Request(base+path,None if payload is None else json.dumps(payload).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=timeout) as response:return json.load(response)
model=api("/v1/models")["data"][0]["id"]
rows=[]
def one(repeats):
    if repeats:
        filler=" wool lantern harbor snow orchard fence blue meadow."
        prompt=(f"{secrets.token_hex(16)} Synthetic near-cold prefill. Read these records.\n"+filler*(repeats//2)+"\nThe designated single-letter code is Z.\n"+filler*(repeats-repeats//2)+"\nReply with exactly the designated single-letter code and nothing else.")
        expected="Z"
    else:prompt="Reply with only A.";expected="A"
    payload=dict(model=model,messages=[dict(role="user",content=prompt)],max_tokens=1,temperature=1,stream=False,chat_template_kwargs={"enable_thinking":False})
    start=time.monotonic();result=api("/v1/chat/completions",payload,150 if not repeats else 480);wall=time.monotonic()-start
    usage=result["usage"];content=result["choices"][0]["message"].get("content","")
    row=dict(repeats=repeats,seconds=wall,content=content,prompt_tokens=usage["prompt_tokens"],completion_tokens=usage["completion_tokens"],cached_tokens=usage.get("prompt_tokens_details",{}).get("cached_tokens",0))
    assert row["completion_tokens"]==1 and row["cached_tokens"]<=32,row
    assert content.strip()==expected,row
    return row
try:
    for repeats,concurrency in [(900,1),(7200,1),(14500,1),(900,4),(900,8)]:
        started=time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(concurrency) as pool: batch=list(pool.map(one,[repeats]*concurrency))
        seconds=time.monotonic()-started
        row=dict(concurrency=concurrency,repeats=repeats,wall_seconds=seconds,prompt_tokens=sum(x["prompt_tokens"] for x in batch),client_prefill_tps=sum(x["prompt_tokens"]-x["cached_tokens"] for x in batch)/seconds,rows=batch)
        rows.append(row);Path("prefill-matrix-result.json").write_text(json.dumps(dict(status="running",cases=rows),indent=2));print(json.dumps(row),flush=True)
    Path("prefill-matrix-result.json").write_text(json.dumps(dict(status="passed",cases=rows),indent=2))
except BaseException as error:
    details=dict(type=type(error).__name__,message=str(error))
    if isinstance(error,urllib.error.HTTPError):details["body"]=error.read(8192).decode(errors="replace")
    Path("prefill-matrix-result.json").write_text(json.dumps(dict(status="failed",cases=rows,error=details),indent=2));raise
