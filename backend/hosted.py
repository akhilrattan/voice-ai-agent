"""Single-owner Render entry point. Run with one worker."""
import os
import secrets
from collections import deque
from time import monotonic
from pathlib import Path

from fastapi import Request, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.security import HTTPBasic
from fastapi.staticfiles import StaticFiles

os.environ["ENABLE_LOCAL_VOICE"] = "false"
os.environ["JOI_LOCAL_MEMORY"] = "false"
os.environ["CORS_ORIGINS"] = ""
from main_api import app

password = os.environ.get("JOI_PASSWORD", "").encode()
if len(password) < 20:
    raise RuntimeError("Set JOI_PASSWORD to a random password of at least 20 characters")

auth = HTTPBasic(auto_error=False)
recent = deque()
ui = Path(__file__).resolve().parent.parent / "voice-agent-frontend"
app.mount("/assets", StaticFiles(directory=ui / "assets"), name="assets")


@app.middleware("http")
async def private_access(request: Request, call_next):
    if request.url.path == "/health" and request.method == "GET":
        return await call_next(request)
    try:
        credentials = await auth(request)
    except HTTPException:
        credentials = None
    if not credentials or credentials.username != "joi" or not secrets.compare_digest(
        credentials.password.encode(), password
    ):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Joi"'})
    if request.method not in {"GET", "HEAD"}:
        if request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
            return Response(status_code=403)
        if request.headers.get("origin") not in (None, "https://" + request.headers["host"]):
            return Response(status_code=403)
        size = request.headers.get("content-length", "")
        limit = 26 * 1024**2 if request.url.path == "/load-document" else 16384
        if not size.isdecimal() or len(size) > 9 or int(size) > limit:
            return Response(status_code=413)
        now = monotonic()
        while recent and recent[0] <= now - 60:
            recent.popleft()
        if len(recent) >= 10:
            return Response(status_code=429)
        recent.append(now)
    response = (FileResponse(ui / "index.html") if request.url.path == "/" and
                request.method == "GET" else await call_next(request))
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
    return response
