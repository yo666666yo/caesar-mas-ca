"""Structural checks shared by the off-benchmark pilot, final verification and local audit."""
import json
import re
import hashlib
from collections import Counter
from pathlib import Path

PROTOCOL="numbered-web-v2"


def require(condition,diagnostic):
    if not condition:
        raise ValueError(diagnostic)


def fingerprint(qids):
    return hashlib.sha256(json.dumps(list(qids),ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def inspect_trace(row):
    counts=Counter(questions=1)
    plans=row["plan_events"]
    rounds=row["rounds"]
    counts["malformed"]=int(bool(row["malformed"]))
    require(rounds and len(rounds)<=20 and len(row["answers"])==len(rounds),"round history mismatch")
    require(len(plans)==len(row["planner"]),"inconsistent planner logs")
    require(row["ended"] in ("done","length","rounds"),"missing stop reason")
    counts["ended_"+row["ended"]]=1
    require(len(plans)==len(rounds)+(row["ended"]=="done"),"missing plan")
    for i,(text,p) in enumerate(zip(row["planner"],plans)):
        counts["plans"]+=1
        action=p.get("review_action","")
        if action:
            require(i>=2 and rounds[i-1]["meta"]["new_findings"]==0,"review without stall")
            require(rounds[i-1]["meta"]["repeated_tasks"] or rounds[i-2]["meta"]["new_findings"]==0,"premature review")
            require(action==("DONE" if p["done"] else "MORE") and
                    (p["done"] or p["tokens"]>=7 and text.startswith("1.")),"invalid review")
            counts["review_"+action.lower()]+=1
        counts["token_limit"]+=int(not p["stopped"])
        counts["tagged"]+=int(bool(p["tags"]))
        counts["done"]+=int(p["done"])
        probe=p["candidates"]
        require(0<=probe["overridden"]<=probe["inspected"]<=p["tokens"],"bad planner audit")
        counts["planner_inspected"]+=probe["inspected"]
        counts["planner_overridden"]+=probe["overridden"]
        counts["planner_preferred_tags"]+=probe["top_tags"]
        counts["planner_preferred_tag_start"]+=int(probe["top_start"]=="tag")
        counts["planner_reason_"+p["reason"]]+=1
        require(1<=p["tokens"]<=256 and p["done"]==(text.strip()=="DONE"),"invalid planner budget or decision")
        if p["lines"]:
            nonempty=[l.strip() for l in text.splitlines() if l.strip()]
            if (len(nonempty)!=p["lines"] or any(not l.startswith(f"{i}.") for i,l in enumerate(nonempty,1))):
                counts["layout_mismatch"]+=1
    seen_plans=set()
    for rd,p in zip(rounds,plans):
        counts["rounds"]+=1
        counts["fallback"]+=int(bool(rd["meta"].get("fallback")))
        require(1<=len(rd["plan"])<=4 and len(rd["workers"])==len(rd["plan"]),"invalid dispatch count")
        require(len(rd["plan"])==p["lines"] or rd["meta"].get("fallback"),"missing assignment")
        norm=tuple(" ".join(x.lower().split()) for x in rd["plan"])
        counts["repeat_round"]+=int(norm in seen_plans)
        seen_plans.add(norm)
        for line,b in zip(rd["plan"],rd["workers"]):
            require(b["subtask"]==line and not b["pruned"],"dispatch mismatch")
            counts["workers"]+=1
            counts["verified"]+=int(b["status"]=="verified")
            words=re.findall(r"\b[a-zA-Z]{2,}\b",line.lower())
            if len(set(words))<2 or len(words)>=12 and len(set(words))<len(words)*.25:
                counts["weak_line"]+=1
            history={}
            commands=[kind for kind,_ in b["steps"] if kind in ("search","open")]
            require(commands==[e["kind"] for e in b["web_events"]] and len(commands)<=19,"worker trace mismatch")
            for event in b["web_events"]:
                kind=event["kind"]
                counts[kind]+=1
                if kind=="search":
                    counts["clipped_ids"]+=event.get("clipped",0)
                    require(len(event["ids"])==len(event["docs"]),"invalid search trace")
                    for i,d in zip(event["ids"],event["docs"]):
                        require(i>0 and re.fullmatch("[0-9a-f]{24}",d),"invalid search number")
                        require(history.setdefault(i,d)==d,"reassigned search id")
                    continue
                outcome=event["outcome"]
                counts["open_"+outcome]+=1
                counts["numeric"]+=int(event["numeric"])
                if outcome=="unknown_id":
                    require(event["id"]==0 and "attempts" not in event,"unseen result reached service")
                    counts["unresolved_numeric"]+=int(event["numeric"])
                    continue
                require(event["id"] in history and history[event["id"]]==event["doc"],"wrong document")
                require(outcome in ("page","search_page","excerpt","unavailable"),"invalid evidence")
                counts["resolved"]+=1
                counts["has_text"]+=int(outcome!="unavailable")
                counts["body"]+=int(outcome in ("page","search_page"))
                counts["cache"]+=int(event["cache"] and not event["merged"])
                counts["merged"]+=int(event["merged"])
                attempts=event["attempts"]
                require(len(attempts)<=2,"too many fetch attempts")
                if event["cache"] or event["merged"]:
                    require(not attempts,"redundant cached request")
                else:
                    require(len(attempts)>0,"missing fetch attempt")
                    counts["unique_reads"]+=1
                    counts["retried"]+=int(len(attempts)>1)
                    counts["rescued"]+=int(len(attempts)>1 and outcome=="page")
                for j,a in enumerate(attempts):
                    require(a["attempt"]==j+1 and (j==0 or attempts[j-1]["retryable"]),"incorrect retry")
                    require(not a["rid"] or re.fullmatch("[0-9a-f]{24}",a["rid"]),"raw request id")
                    counts["attempts"]+=1
                    counts["fetch_"+a["outcome"]]+=1
                    counts["fetch_api_http_"+str(a["http"] or "unknown")]+=1
                    counts["target_"+str(a["status"] or "unknown")]+=1
                    counts["tool_errors"]+=int(a["tool_error"])
    return counts


def check_pilot(traces,result,scores,qids,models):
    require(result["protocol"]==PROTOCOL and result["bench"]=="jsonl" and result["mode"]=="decompose","wrong pilot")
    require([result[k+"_model"] for k in ("planner","worker","aggregator")]==list(models),"unexpected pilot models")
    require(result["judge"]=="deepseek-v4-pro" and not result["greedy_judge_unparsed"],"judge parsing")
    require([r["qid"] for r in traces]==qids and set(qids)==set(scores),"pilot coverage")
    require(all(scores[q]["greedy"] in ([0.0],[1.0]) for q in qids),"invalid pilot grade")
    require(not result["judge_stats"]["failures"] and not result["judge_stats"]["unparsed"],"pilot grading failure")
    totals=Counter()
    for r in traces:
        c=inspect_trace(r)
        totals.update(c)
        require(c["search"]>0 and r["answer_text"].strip(),"no worker search or answer")
        require(not any(c[k] for k in ("fallback","malformed","tagged","layout_mismatch","weak_line")),"pilot planning issue")
        require(c["rounds"]<20 and c["done"]==1 and c["ended_done"]==1,"planner did not finish normally")
        require(c["repeat_round"]<max(2,c["rounds"]/2),"repeated work")
    require(totals["verified"]>0,"no verifiable evidence")
    require(totals["token_limit"]*4<=totals["plans"],"excessive planner truncation")
    if totals["numeric"]:
        require(totals["unresolved_numeric"]*5<=totals["numeric"],"too many invalid document numbers")
    if totals["resolved"]>=5:
        require(totals["has_text"]>0,"all opens failed")
    return dict(totals)


def load_group(folder,bench):
    f=Path(folder)
    traces=[json.loads(l) for l in (f/(bench+"_greedy.jsonl")).read_text().splitlines()]
    result=json.loads((f/"result.json").read_text())
    scores=json.loads((f/"per_question.json").read_text())
    return traces,result,scores
