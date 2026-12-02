import os
import concurrent.futures,json,runpy,secrets,threading,time,urllib.request,subprocess
from pathlib import Path
base=os.environ.get("BASE_URL","http://127.0.0.1:18020")
with urllib.request.urlopen(base+"/v1/models",timeout=5) as response:model=json.load(response)["data"][0]["id"]
helpers=runpy.run_path(str(Path(__file__).with_name("seeded-bench.py")))
ready=[threading.Event(),threading.Event()]
gate=threading.Barrier(3,timeout=540)
started=time.monotonic()
def long_request(index):
    marker="DUAL-"+secrets.token_hex(8)
    filler=" wool lantern harbor snow orchard fence blue meadow."
    prompt=(f"Independent dual-context case {secrets.token_hex(8)}, stream {index}. Read these records.\n"
            +filler*57500+f"\nThe designated verification code is {marker}.\n"
            +filler*57500+"\nFirst return the designated verification code exactly, then write a detailed 10,000-word English implementation checklist for reliable payment webhooks.")
    # The unique prefix makes the two long histories independent.
    payload=dict(model=model,messages=[dict(role="user",content=prompt)],max_tokens=8192,
                 temperature=1,stream=True,stream_options={"include_usage":True},
                 chat_template_kwargs={"enable_thinking":False})
    warm_payload=dict(payload,max_tokens=1,stream=False)
    warm_payload.pop("stream_options",None)
    warm_req=urllib.request.Request(base+"/v1/chat/completions",json.dumps(warm_payload).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(warm_req,timeout=480) as response:
        warm_usage=json.load(response)["usage"]
    assert warm_usage["prompt_tokens"]>=1000000,warm_usage
    req=urllib.request.Request(base+"/v1/chat/completions",json.dumps(payload).encode(),{"Content-Type":"application/json"})
    gate.wait()
    begin=time.monotonic()
    first=last=None
    answer=""
    usage={}
    with urllib.request.urlopen(req,timeout=900) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip()==b"[DONE]":continue
            event=json.loads(line[5:])
            usage=event.get("usage") or usage
            for choice in event.get("choices",[]):
                text=choice.get("delta",{}).get("content") or ""
                if text:
                    last=time.monotonic()
                    if first is None:
                        first=last
                        ready[index].set()
                    answer+=text
    return dict(index=index,cached_tokens=usage.get("prompt_tokens_details",{}).get("cached_tokens",0),warm_prompt_tokens=warm_usage["prompt_tokens"],prompt_tokens=usage.get("prompt_tokens"),completion_tokens=usage.get("completion_tokens"),
                retrieval_match=marker in answer[:160],ttft=first-begin if first else None,
                first=first,last=last,decode_tps=(usage["completion_tokens"]-1)/(last-first) if first and last>first else None)
def short_request(index):
    begin=time.monotonic()
    row=helpers["run"](base,model,940000+index)
    return row,begin,time.monotonic()
shorts=[]
image_begin=image_end=None
with concurrent.futures.ThreadPoolExecutor(2) as long_pool:
    futures=[long_pool.submit(long_request,i) for i in range(2)]
    gate.wait()
    deadline=time.monotonic()+700
    while not all(event.is_set() for event in ready):
        if time.monotonic()>deadline or any(f.done() for f in futures):break
        time.sleep(.2)
    if all(event.is_set() for event in ready) and not any(f.done() for f in futures):
        with concurrent.futures.ThreadPoolExecutor(8) as short_pool:
            shorts=list(short_pool.map(short_request,range(8)))
        image_begin=time.monotonic()
        with Path("highres.jsonl").open("w") as output,Path("highres.err").open("w") as error:
            subprocess.run(["python3",str(Path(__file__).with_name("highres.py"))],stdout=output,stderr=error,check=True,timeout=240)
        image_end=time.monotonic()
    longs=[f.result() for f in futures]
overlap_start=max(x["first"] for x in longs)
overlap_end=min(x["last"] for x in longs)
fully_overlapped=(len(shorts)==8 and overlap_start<overlap_end
                 and all(overlap_start<=begin<end<=overlap_end for _,begin,end in shorts))
result=dict(prefix_warmed=True,highres_fully_overlapped=(image_begin is not None and overlap_start<=image_begin<image_end<=overlap_end),long_requests=longs,short_requests=len(shorts),fully_overlapped=fully_overlapped,
            overlap_seconds=max(0,overlap_end-overlap_start),wall_seconds=time.monotonic()-started)
for x in longs:
    x["first"]-=started
    x["last"]-=started
if shorts:
    result["short"]=helpers["summarize"]([x for x,_,_ in shorts],max(end for _,_,end in shorts)-min(begin for _,begin,_ in shorts))
Path("dual-cached-result.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!="short"}),flush=True)
assert all(x["retrieval_match"] and 1000000<=x["prompt_tokens"]<=1048576-x["completion_tokens"] for x in longs)
assert fully_overlapped,"Two long output windows and eight short requests did not fully overlap"

assert all(x["cached_tokens"]>=1000000 for x in longs), "Long prefix was not reused"
assert result["highres_fully_overlapped"], "Image request did not finish within both long decode windows"
