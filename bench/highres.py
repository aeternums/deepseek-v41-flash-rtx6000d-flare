import os
import base64,json,struct,urllib.request,zlib
from pathlib import Path
size=2048
def chunk(kind,data):
    return struct.pack("!I",len(data))+kind+data+struct.pack("!I",zlib.crc32(kind+data)&0xffffffff)
row=b"\x00"+bytes((255,0,0))*size
png=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack("!IIBBBBB",size,size,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(row*size))+chunk(b"IEND",b"")
url="data:image/png;base64,"+base64.b64encode(png).decode()
base=os.environ.get("BASE_URL","http://127.0.0.1:18020")
with urllib.request.urlopen(base+"/v1/models",timeout=5) as response:model=json.load(response)["data"][0]["id"]
payload={"model":model,"messages":[{"role":"user","content":[{"type":"text","text":"这四张图都是同一种颜色，只回答该颜色。"}]+[{"type":"image_url","image_url":{"url":url}}]*4}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":False}}
req=urllib.request.Request(base+"/v1/chat/completions",json.dumps(payload).encode(),{"Content-Type":"application/json"})
with urllib.request.urlopen(req,timeout=180) as response: result=json.load(response)
answer=result["choices"][0]["message"]["content"].lower()
assert "红" in answer or "red" in answer,answer
summary={"images":4,"width":size,"height":size,"correct":True,"usage":result.get("usage")}
Path("highres-result.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary))
