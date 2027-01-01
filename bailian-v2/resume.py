"""Import the authenticated, interrupted r4 run into an entirely new r5 store."""
import hashlib
import json
import io
from pathlib import Path
import zipfile
from snapshots import Journal, DOMAIN, acceptable
from broker import hits
from gates import require

PREVIOUS = "bailian-24-c63a-v2-r4"
RECEIPT = "58466aadac0d4a72fb9bac61014cf89f0ad76f3bd8d977c948d5ed4fd47aec3e"
OLD_MANIFEST = "c6d676fc68f3ee5a52c59aa83fa937304e23d0093d3d23569c248a2f37cc4d78"
UNCHANGED_DIR = "results/gaia_qwen3_decompose"
ARCHIVED = ("result.json", "per_question.json", "gaia_greedy.jsonl")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def manifest(hashes):
    return sha(json.dumps(hashes,sort_keys=True,separators=(",",":")).encode())

def check_changes(previous, current):
    require(manifest(previous["hashes"])==OLD_MANIFEST, "unexpected source bundle")
    essentials=lambda v:{k:t for k,t in v.items() if k!="hashes"}
    require(essentials(previous)==essentials(current),"unexpected protocol change")
    before,after=previous["hashes"],current["hashes"]
    changed={name for name in set(before)|set(after) if before.get(name)!=after.get(name)}
    require(changed=={"launch.sh","broker.py","job.py","resume.py"},"unexpected script changes")

def recover_share(here,store,private,secret,metadata):
    old=store.parent/PREVIOUS
    require(old!=store and old.is_dir() and not old.is_symlink(),"missing source")
    for name in ("recovery.bin","partial-v2.rma"):
        require((old/name).is_file() and not (old/name).is_symlink(),"missing recovery file")
    require(not any(private.iterdir()),"new destination required")
    packet=(old/"partial-v2.rma").read_bytes()
    require(sha(packet)==RECEIPT,"partial receipt mismatch")
    wrap=(old/"recovery.bin").read_bytes()
    require(wrap and packet.startswith(wrap),"source envelope mismatch")
    # Existing recovery.bin is required above, so for_job never creates it.
    previous=Journal.for_job(private,old,secret,here/"recovery.pub")
    previous.restore()
    blob=packet[len(wrap):]
    payload=previous.cipher.decrypt(blob[:12],blob[12:],DOMAIN+b"/results")
    with zipfile.ZipFile(io.BytesIO(payload)) as arch:
        saved={k for k in previous.scan(False) if "/parts/" not in k}
        require(set(arch.namelist())==saved,"incomplete restore")
        for name in arch.namelist():
            require(acceptable(name) and arch.read(name)==(private/name).read_bytes(),"restore mismatch")
    source=json.loads((private/"provenance.json").read_text())
    check_changes(source,metadata)
    require((private/"events.log").read_text().strip().endswith(" EXIT 1"),"not the expected interruption")
    require(json.loads((private/"pilot.json").read_text())["passed"] is True,"missing original pilot")
    require((private/"websearch_cache").is_dir(),"missing shared cache")
    complete=list((private/"results").glob("*/result.json"))
    require(complete==[private/UNCHANGED_DIR/"result.json"],"unexpected completed groups")
    usage=json.loads((private/"usage.json").read_text())
    require(usage.get("search_error_498",0)==1,"unexpected error history")
    checksums={k:sha((private/UNCHANGED_DIR/k).read_bytes()) for k in ARCHIVED}
    # Keep the previous hashes and billable work in the new receipt.
    metadata["resume"]={"from":PREVIOUS,"sha256":RECEIPT,"previous_hashes":source["hashes"],
                        "imported_segments":previous.number,"unchanged":checksums,"usage_at_restart":usage}
    print("RESTORE-VERIFIED", previous.number, "segments, first group unchanged", flush=True)

def test_search(client):
    counted=[]
    def mark():counted.append(True)
    fixture={"content":[{"text":json.dumps({"pages":[{"url":"https://example.com/","snippet":"","content":""}]})}]}
    require(hits(fixture,mark)==[] and counted==[True],"unusable page must be a counted empty result")
    doc=client.invoke("EnhancedSearch", {"query":"PEP 8 Python style guide site:peps.python.org"})
    require(hits(doc,mark) and counted==[True],"live enhanced search test failed")
    print("SEARCH-CHECK empty fixture and one independent live EnhancedSearch request passed",flush=True)

def unchanged(private,metadata):
    for name,expected in metadata["resume"]["unchanged"].items():
        require(sha((private/UNCHANGED_DIR/name).read_bytes())==expected,"completed GAIA files changed")
    print("GAIA-INTACT 3 files checked",flush=True)
