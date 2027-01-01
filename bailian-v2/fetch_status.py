"""Normalize WebFetch responses. Do not propagate raw provider errors or signed URLs."""
import hashlib
import json
import re

from gateway import GatewayError

TRANSIENT = (408, 425, 429, 500, 502, 503, 504)
FATAL = (401, 402, 403, 498, 499)


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:24] if value else ""


def code(value):
    return int(value) if re.fullmatch("[1-5][0-9]{2}", str(value)) else 0


def failure(reason, *, http=0, target=0, tool=False, rid="", transient=False):
    return {"outcome": reason, "http": http, "status": target, "tool_error": bool(tool),
            "rid": rid, "retryable": transient, "body": ""}


def classify(item):
    if not isinstance(item, dict):
        raise GatewayError(498, "MissingFetchResult")
    is_error = bool(item.get("isError") or item.get("is_error"))
    rid = digest(item.get("_request_id"))
    http = code(item.get("_http"))
    fields = dict(item)
    texts = []
    for block in item.get("content") or []:
        if isinstance(block,dict) and isinstance(block.get("text"),str):
            text = block["text"]
            try:
                doc = json.loads(text)
            except ValueError:
                doc = {}
            if isinstance(doc,dict):
                fields.update(doc)
            if is_error:
                texts.append(text[:1200])
    for key in ("structuredContent","structured_content","data","error"):
        if isinstance(fields.get(key),dict):
            fields.update(fields[key])
    status = code(fields.get("target_status_code") or fields.get("targetStatusCode"))
    meta = {"http":http,"target":status,"tool":is_error,"rid":rid}
    if status and not 200 <= status < 300:
        return failure("target_http", transient=status in TRANSIENT, **meta)
    if is_error:
        # A tool-domain failure has no implied transport status. In particular,
        # do not turn 'toolError' into a fabricated HTTP 502.
        summary = " ".join(texts+[str(fields.get(k,""))[:500] for k in
                           ("message","code","error_code","error","error_message")])
        if re.search(r"Throttl|RateLimit|TooManyRequests|rate limit|限流|请求过于频繁",summary,re.I):
            return failure("rate_limited",transient=True,**meta)
        if re.search(r"Timeout|timed? ?out|超时",summary,re.I):
            return failure("timeout",transient=True,**meta)
        if re.search(r"access denied|forbidden|robots\.txt|refused|拒绝|无权访问|禁止",summary,re.I):
            return failure("denied",**meta)
        if re.search(r"invalid.?url|unsupported|not found|无效|不支持|非法",summary,re.I):
            return failure("unsupported",**meta)
        if re.search(r"temporarily unavailable|service unavailable|connection reset|暂时不可用",summary,re.I):
            return failure("unavailable",transient=True,**meta)
        return failure("tool_error",**meta)
    if not status and any(key in fields for key in ("target_status_code","targetStatusCode")):
        return failure("target_unknown",**meta)
    if fields.get("error") or fields.get("error_message") or fields.get("success") is False:
        return failure("embedded_error",**meta)
    if not status and not isinstance(fields.get("content"),str):
        raise GatewayError(498,"NoFetchFields")
    text = fields.get("content")
    if not isinstance(text,str) or not text.strip():
        return failure("no_text",**meta)
    return dict(failure("page",**meta),body=text)


def transport(status,reason,rid=""):
    if status in FATAL:
        raise GatewayError(status,reason)
    if status==200:
        return failure("api_error",http=status,rid=rid)
    if status == 429:
        return failure("rate_limited",http=status,rid=rid, transient=True)
    return failure("http_error" if status else "network_error",http=status,rid=rid,
                   transient=status in TRANSIENT or not status)
