"""Off-benchmark service and model checks. Successful validation is required before starting the four runs."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import time
from collections import Counter
from urllib.parse import urlsplit
import subprocess
import sys
from bridge import request
from enhanced_web import Enhanced
from fetch_status import digest
from gates import inspect_trace, load_group, check_pilot, require, PROTOCOL
from rolemas import team as T, tools

QUESTIONS=[
    dict(qid="pilot-pep",question="Look up PEP 8. Which programming language does its style guide concern? Give only the language name.",answer="Python"),
    dict(qid="pilot-iana",question="What is the main heading on the home page at https://example.com/? Give the two words in the heading.",answer="Example Domain"),
    dict(qid="pilot-orbits",question="Use NASA sources to find the launch years of the Hubble Space Telescope and the James Webb Space Telescope. Subtract the earlier year from the later one and give only the integer.",answer="31")]
SOURCES=["https://peps.python.org/pep-0008/","https://example.com/","https://www.nasa.gov/mission/sts-31/","https://science.nasa.gov/mission/webb/launch/"]
VERSION=2


def emit(path,v):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,ensure_ascii=False,sort_keys=True)+"\n")
    tmp.replace(path)


def probe(folder):
    Enhanced.request=staticmethod(request)
    web=Enhanced(folder/"probe",workers=2)
    block=T.Block("Open a search result by the displayed number")
    choices=[]
    for query in ("PEP 8 Python style guide site:peps.python.org", "NASA Hubble STS-31 launch site:nasa.gov"):
        hits=web.search([query],7)[0]
        if not hits:continue
        numbered=T.number_hits(block,hits)
        for hit,shown in zip(hits,numbered):
            i,url=T.resolve_id(block,shown["docid"])
            require(i and url==hit["docid"],"live mapping")
            if (urlsplit(url).hostname or "").lower() in ("peps.python.org","www.python.org","www.nasa.gov","science.nasa.gov"):
                choices.append((i,url))
    require(block.shown_ids,"no live search hits")
    require(T.resolve_id(block,"0")==T.resolve_id(block,"999999")==(0,None),"unknown id accepted")
    if not choices:choices=[(1,block.shown_ids[0])]
    opened=[]
    for i,url in choices[:4]:
        text,e=web.open_logged([url],220)[0]
        require(e["doc"]==digest(block.shown_ids[i-1]),"resolved wrong URL")
        opened.append(dict(id=i,chars=len(text or ""),**e))
        if text and len(text)>=30:break
    require(any(r["chars"]>=30 for r in opened),"no usable mapped search result")
    # Test the real WebFetch endpoint independently even if a search hit had a full cached page.
    checks=[]
    for target,need in zip(SOURCES+["https://www.python.org/","https://www.aliyun.com/"],
                           ("python","example domain","hubble","webb","python","阿里云")):
        d=request("fetch",target)
        text=tools.plain_text(d["body"])
        active=d["outcome"]=="page" and d["http"]==200 and len(text)>=30 and need in text.lower()
        checks.append({**{k:v for k,v in d.items() if k!="body"},"probe_id":len(checks)+1,"passed":active,"chars":len(text)})
        print("FETCH-CHECK",len(checks),d["outcome"],d["http"],d["status"],len(text),active,flush=True)
        if active:break
    require(any(i["passed"] for i in checks),"no verified WebFetch body")
    return dict(documents=len(block.shown_ids),opened=opened,direct=checks)


def main():
    here=Path(os.environ["RM_HOME"])
    private=here/"private"
    status=private/"pilot.json"
    pilot=private/"pilot"
    pilot.mkdir(exist_ok=True)
    test_file=pilot/"tasks.jsonl"
    test_file.write_text("".join(json.dumps(q)+"\n" for q in QUESTIONS))
    qids=[q["qid"] for q in QUESTIONS]
    m=os.environ["MODEL"]
    s=os.environ["SWARM"]
    specs={"qwen3":[m,m,m],"swarm":[s,m,m]}
    payload=dict(version=VERSION,protocol=PROTOCOL,passed=False,groups={},questions=QUESTIONS,sources=SOURCES)
    if status.exists():
        prior=json.loads(status.read_text())
        if prior.get("passed"):
            require(prior["version"]==VERSION and prior["protocol"]==PROTOCOL and prior["questions"]==QUESTIONS,"wrong pilot")
            for k,v in specs.items():
                g=prior["groups"][k]
                check_pilot(g["traces"],g["result"],g["scores"],qids,v)
            require(any(a["passed"] for a in prior["probe"]["direct"]),"invalid restored probe")
            print("PILOT-PASS restored",flush=True)
            return
    require(not any(Path(os.environ["RESULTS"]).iterdir()) and not any(Path(os.environ["CACHE"]).iterdir()),"dirty initial formal state")
    start=time.monotonic()
    try:
        payload["phase"]="probe"
        emit(status,payload)
        payload["probe"]=probe(pilot)
        emit(status,payload)
        for key,(planner,worker,agg) in specs.items():
            payload["phase"]=key
            emit(status,payload)
            print("PILOT-START",key,len(qids),flush=True)
            out=pilot/key
            cmd=[sys.executable,str(here/"bridge.py"),"-m","rolemas.evaluate","--bench","jsonl","--data",str(test_file),
                 "--planner-model",planner,"--worker-model",worker,"--aggregator-model",agg,
                 "--mode","decompose","--device","cuda","--batch",str(len(QUESTIONS)),"--judge","deepseek",
                 "--search","deepseek","--cache",str(pilot/(key+"-cache")),"--out",str(out),"--max-requests","0"]
            if key=="swarm":cmd+=["--planner-device","cuda:1"]
            with (private/"pilot.log").open("a") as log:
                subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
            traces,result,scores=load_group(out,"jsonl")
            counts=Counter()
            payload["groups"][key]=dict(traces=traces,result=result,scores=scores)
            emit(status,payload)
            for r in traces:counts.update(inspect_trace(r))
            print("PILOT-STATS",key,json.dumps(dict(counts),separators=(",",":")),flush=True)
            payload["groups"][key]["summary"]=check_pilot(traces,result,scores,qids,specs[key])
            emit(status,payload)
        payload["usage"]=request("usage",None)
        require(payload["usage"].get("judge_ok",0)>=len(qids)*2,"pilot judge incomplete")
        payload["passed"]=True
        payload["phase"]="pass"
        print("PILOT-PASS 6 off-benchmark samples",flush=True)
    except Exception as exc:
        payload["passed"]=False
        payload["detail"]=str(exc)[:140] if isinstance(exc,ValueError) and type(exc) is ValueError else type(exc).__name__
        print("PILOT-STOP",payload["phase"],payload["detail"],flush=True)
        raise
    finally:
        payload["elapsed_seconds"]=round(time.monotonic()-start,1)
        emit(status,payload)

if __name__=="__main__":main()
