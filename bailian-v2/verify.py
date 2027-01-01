"""Verify the v1-matched cohort, the v2 gate, then all v2 traces and scores."""
from pathlib import Path
from collections import Counter
import hashlib, json, os, sys
from gates import fingerprint, require, inspect_trace, check_pilot, load_group, PROTOCOL
from rolemas import data as D
from rolemas.config import Config
from pilot import QUESTIONS, VERSION

LOCKED={"gaia":(127,"341910e6521055ca9246a8ab270b3c6d4a14f1d6c38fff86bd55c2207ed6366e"),
        "browsecomp":(300,"3348ef7c613d77b04dc2d18d568433f265d228955fcb7532a1061795ddea13f0")}
CFG="b7ec5ea87a1cece4678ef96a7141ebbaef581c408315d0818f7903fa70724990"


def cohorts():
    benches={"gaia":D.load_gaia(os.environ["GAIA"]),
        "browsecomp":D.browsecomp_subset(os.environ["BC_CSV"],"data/browsecomp_eval300_seed2027.json")}
    require(hashlib.sha256(json.dumps(Config().to_dict(),sort_keys=True).encode()).hexdigest()==CFG,"budget drift")
    for bench,data in benches.items():
        n,sha=LOCKED[bench]
        require(len(data)==n and len(set(r["qid"] for r in data))==n,"cohort size")
        require(fingerprint([r["qid"],r["question"],r["answer"]] for r in data)==sha,"cohort drift")
        require(not set(r["question"].strip().lower() for r in QUESTIONS).intersection(r["question"].strip().lower() for r in data),"pilot overlap")
    return benches


def gate(private):
    prior=json.loads((private/"pilot.json").read_text())
    require(prior.get("passed") and prior["version"]==VERSION and prior["protocol"]==PROTOCOL
             and prior["questions"]==QUESTIONS,"validation incomplete")
    require(any(a["passed"] for a in prior["probe"]["direct"]) and
            any(r["chars"]>=30 for r in prior["probe"]["opened"]),"invalid network checks")
    for team,key in (("qwen3","MODEL"),("swarm","SWARM")):
        group=prior["groups"][team]
        require(group["result"]["config"]==Config().to_dict(),"pilot config drift")
        summary=check_pilot(group["traces"],group["result"],group["scores"],[q["qid"] for q in QUESTIONS],
                            [os.environ[key],os.environ["MODEL"],os.environ["MODEL"]])
        require(summary==group["summary"],"pilot audit mismatch")
    return prior


def check(root,benches,rev):
    require((root/"commit.txt").read_text().strip()==rev,"incorrect base commit")
    report={}
    for bench,data in benches.items():
        expected=[r["qid"] for r in data]
        for team,key in (("qwen3","MODEL"),("swarm","SWARM")):
            folder=root/f"{bench}_{team}_decompose"
            traces,r,scores=load_group(folder,bench)
            require(r["protocol"]==PROTOCOL and r["config"]==Config().to_dict(),"protocol drift")
            require(r["bench"]==bench and r["mode"]=="decompose" and r["judge"]=="deepseek-v4-pro","judge or benchmark mismatch")
            require(r["planner_model"]==os.environ[key] and r["worker_model"]==r["aggregator_model"]==os.environ["MODEL"],"model mismatch")
            require(r["n_questions"]==len(expected) and set(scores)==set(expected),"bad score coverage")
            require([v["qid"] for v in traces]==expected,"incomplete/out-of-order traces")
            require(all(scores[q]["greedy"] in ([0.0],[1.0]) for q in expected),"bad grade")
            n=sum(scores[q]["greedy"][0] for q in expected)
            require(abs(n/len(expected)-r["greedy_accuracy"])<1e-9 and r["greedy_judge_unparsed"]==0,"bad score or missing final grade")
            counts=Counter()
            for v,row in zip(traces,data):
                require(v["gold"]==row["answer"]==scores[v["qid"]]["gold"],"mismatched reference answer")
                counts.update(inspect_trace(v))
            require(r["greedy_rounds"]["malformed"]==counts["malformed"],"planner summary mismatch")
            require(not counts["fallback"] and not counts["tagged"] and not counts["malformed"],"unexpected malformed plan")
            report[folder.name]=dict(correct=int(n),accuracy=r["greedy_accuracy"],**counts)
            print(folder.name,int(n),"/",len(expected),"unparsed",r["greedy_judge_unparsed"],
                  "done",counts["done"],"malformed",counts["malformed"],"resolved",counts["resolved"],"/",counts["open"],"body",counts["body"],flush=True)
    require(sum(g["questions"] for g in report.values())==854,"bad total")
    return report


if __name__=="__main__":
    groups=cohorts()
    if sys.argv[1]=="--cohort":
        print("V1-MATCH 127+300 ordered questions, references and budgets verified")
        sys.exit(0)
    root=Path(os.environ["RESULTS"])
    gate(root.parent)
    if sys.argv[1]=="--gate":
        print("PILOT-VERIFIED")
        sys.exit(0)
    report=check(root,groups,sys.argv[1])
    (root.parent/"diagnostics.json").write_text(json.dumps(report,sort_keys=True,indent=2))
    print("ALL FOUR V2 RUNS VERIFIED 854")
