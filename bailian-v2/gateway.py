"""RoleMAS / Alibaba Cloud Model Studio. No key in argv, logs or persisted configuration."""
from __future__ import annotations

import base64
import getpass
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import ssl
import sys
import time
import urllib.error

WORKSPACE = r"ws-[a-z0-9]{10,30}"
SERVERS = {"EnhancedSearch": "search_pro", "WebFetch": "web_fetch"}
MODEL = "deepseek-v4-pro"
PROTOCOL = "2025-03-26"


def unwrap(private, sealed):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    payload = private.decrypt(base64.b64decode(sealed, validate=True), padding.OAEP(
        mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=b"RoleMAS-23"))
    v = json.loads(payload)
    if not re.fullmatch(WORKSPACE, v["ws"]) or not re.fullmatch(r"sk-[A-Za-z0-9_./+=-]{20,220}", v["key"]):
        raise ValueError("Invalid account format")
    return v["ws"], v["key"]


def credentials(inbox=None, wait_s=7200, ready=None):
    """Generate a fresh recipient key for one live process. Only ciphertext may go on a shared volume."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    private = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    der = private.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    code = hashlib.sha256(der).hexdigest()[:24]
    flag = "ROLEMAS-RECIPIENT"
    public = base64.b64encode(der).decode("ascii")
    print(flag, code, flush=True)
    for n in range(0, len(public), 72):
        print("RM-PUB-%02d %s" % (n // 72, public[n:n + 72]), flush=True)
    if inbox is None:
        return unwrap(private, getpass.getpass("SEALED-INPUT " + code + " ").strip())
    inbox = Path(inbox)
    inbox.mkdir(exist_ok=True, parents=True)
    lines = ["ROLEMAS-RECIPIENT " + code] + [
        "RM-PUB-%02d %s" % (n // 72, public[n:n + 72]) for n in range(0, len(public), 72)]
    (inbox / (code + ".pub")).write_text("\n".join(lines) + "\n")
    p = inbox / (code + ".sealed")
    print("WAIT-SEALED", code, flush=True)
    until = time.monotonic() + wait_s
    while time.monotonic() < until:
        if ready is not None and ready.done():
            ready.result()
        try:
            if p.is_file() and 512 <= p.stat().st_size <= 520:
                return unwrap(private, p.read_text().strip())
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(4)
    raise TimeoutError("No envelope for this job")


class GatewayError(Exception):
    def __init__(self, status, code, request_id=""):
        self.status = int(status)
        self.code = tag(code)
        self.request_id = request_id
        super().__init__("Model Studio HTTP %d %s" % (self.status, self.code))


def tag(s):
    if isinstance(s, str) and re.fullmatch(r"[A-Za-z_0-9.-]{1,64}", s) and "sk-" not in s.lower():
        return s
    return "unknown"


class Gateway:
    def __init__(self, workspace, key):
        if not re.fullmatch(WORKSPACE, workspace):
            raise ValueError("Workspace id")
        self.host = workspace + ".cn-beijing.maas.aliyuncs.com"
        self.key = key
        self.ctx = ssl.create_default_context()

    def request(self, path, body=None, headers=None, timeout=70):
        if not path.startswith(("/api/v1/mcp/servers/", "/api/v1/mcps/", "/compatible-mode/v1/")):
            raise ValueError("Unexpected route")
        h = {"User-Agent": "rolemas/1.0", "Content-Type": "application/json",
             "Authorization": "Bearer " + self.key, "Accept": "application/json"}
        h.update(headers or {})
        conn = http.client.HTTPSConnection(self.host, timeout=timeout, context=self.ctx)
        try:
            conn.request("GET" if body is None else "POST", path,
                         body=None if body is None else json.dumps(body).encode(), headers=h)
            r = conn.getresponse()
            session = r.getheader("Mcp-Session-Id")
            if r.status == 202:
                return {}, session
            try:
                if r.getheader("Content-Type", "").startswith("text/event-stream"):
                    doc = None
                    for line in r:
                        if line.startswith(b"data:"):
                            event = json.loads(line[5:].strip())
                            if "id" in event:
                                doc = event
                                break
                else:
                    doc = json.loads(r.read(32 * 1024 * 1024))
            except (ValueError, UnicodeError):
                raise GatewayError(r.status, "unexpectedBody") from None
            if not isinstance(doc, dict):
                raise GatewayError(r.status, "unexpectedBody")
            error = doc.get("error")
            if not 200 <= r.status < 300 or doc.get("success") is False or error:
                name = doc.get("code") or doc.get("error_code") or (error.get("code") if isinstance(error, dict) else "")
                raise GatewayError(r.status, str(name), doc.get("request_id",""))
            if path.endswith("/tools/call"):
                doc["_transport_status"] = r.status
            return doc, session
        finally:
            conn.close()

    def rpc(self, server, method, params, session=None):
        if server not in SERVERS:
            raise ValueError("Unsupported tool")
        headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": PROTOCOL}
        if session:
            headers["Mcp-Session-Id"] = session
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if not method.startswith("notifications/"):
            body["id"] = secrets.randbits(30)
        d, sid = self.request("/api/v1/mcps/" + server + "/mcp", body, headers)
        return d.get("result", {}), sid

    def init(self, server):
        _, sid = self.rpc(server, "initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                          "clientInfo": {"name": "rolemas", "version": "1.0"}})
        if sid:
            self.rpc(server, "notifications/initialized", {}, sid)
        return sid

    def list_tools(self, server, kind="rest"):
        if server not in SERVERS:
            raise ValueError("Unsupported tool")
        if kind == "rest":
            d, _ = self.request("/api/v1/mcp/servers/" + server + "/tools")
            return d["data"]
        s = self.init(server)
        d, _ = self.rpc(server, "tools/list", {}, s)
        return d["tools"]

    def invoke(self, server, arguments, kind="rest", session=None):
        name = SERVERS[server]
        if kind == "rest":
            d, _ = self.request("/api/v1/mcp/servers/" + server + "/tools/call",
                                {"tool_name": name, "tool_params": arguments})
            item = d["data"]
        else:
            item, _ = self.rpc(server, "tools/call", {"name": name, "arguments": arguments}, session)
        if server=="WebFetch" and kind=="rest":
            if not isinstance(item,dict):
                raise GatewayError(498,"FetchSchema")
            return dict(item,_http=d.get("_transport_status",0),_request_id=d.get("request_id",""))
        if item.get("isError") or item.get("is_error"):
            raise GatewayError(200, "toolError")
        return item


def probe(client):
    for name in SERVERS:
        for route in ("rest", "stream"):
            try:
                defs = client.list_tools(name, route)
                for item in defs:
                    schema = item.get("inputSchema") or item.get("input_schema") or {}
                    print("AVAILABLE", name, route, tag(item.get("name")),
                          "required", [tag(k) for k in schema.get("required", [])], flush=True)
                    for k, v in schema.get("properties", {}).items():
                        print("FIELD", tag(k), tag(v.get("type")), str(v.get("default", ""))[:18],
                              str(v.get("description", ""))[:43].replace("\n", " "), flush=True)
                if defs:
                    break
                print("EMPTY", name, route, flush=True)
            except Exception as e:
                print("CAPABILITY", name, route, str(e) if isinstance(e, GatewayError) else type(e).__name__, flush=True)
    try:
        d, _ = client.request("/compatible-mode/v1/models")
        print("MODELS", MODEL, MODEL in {item["id"] for item in d["data"]}, flush=True)
    except Exception as e:
        print("MODEL LIST", str(e) if isinstance(e, GatewayError) else type(e).__name__, flush=True)
    print("METADATA-COMPLETE", flush=True)


if __name__ == "__main__":
    probe(Gateway(*credentials()))
