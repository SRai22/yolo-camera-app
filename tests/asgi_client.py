"""Tiny in-process ASGI caller (no httpx needed in the server image)."""
import json


async def call(app, method, path, body=b"", query="", headers=None, chunk=65536):
    hdrs = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    if body and not any(k == b"content-length" for k, _ in hdrs):
        hdrs.append((b"content-length", str(len(body)).encode()))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": query.encode(), "headers": hdrs,
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000), "root_path": ""}
    chunks = [body[i:i + chunk] for i in range(0, len(body), chunk)] or [b""]
    state = {"i": 0, "status": None, "headers": {}, "body": b""}

    async def receive():
        if state["i"] < len(chunks):
            c = chunks[state["i"]]; state["i"] += 1
            return {"type": "http.request", "body": c, "more_body": state["i"] < len(chunks)}
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg["type"] == "http.response.start":
            state["status"] = msg["status"]; state["headers"] = {k.decode(): v.decode() for k, v in msg["headers"]}
        elif msg["type"] == "http.response.body":
            state["body"] += msg.get("body", b"")

    await app(scope, receive, send)
    data = state["body"]
    try:
        js = json.loads(data) if data else None
    except ValueError:
        js = None
    return state["status"], state["headers"], js
