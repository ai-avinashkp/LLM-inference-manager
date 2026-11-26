"""Per-model endpoints: http://<app>/m/<model-id>/v1/...

Every model gets its own OpenAI-compatible base URL, so a client (or an agent in a
multi-agent system) only needs a base_url - the model is fixed by the URL. Requests are
forwarded to the router with the "model" field filled in; responses (including SSE
streams) are passed through untouched.
"""

from __future__ import annotations

import json
from typing import Callable

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from .config import Settings

_DROP_REQ = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding"}
_DROP_RESP = {"content-length", "connection", "transfer-encoding", "content-encoding", "keep-alive"}

_client: httpx.AsyncClient | None = None


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        # no read timeout: long generations / slow model loads must not be cut off
        _client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=60, pool=10))
    return _client


def _error(status: int, message: str, etype: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": etype, "code": status}}, status_code=status)


def make_router(get_settings: Callable[[], Settings], known_ids: Callable[[], list[str]]) -> APIRouter:
    r = APIRouter(tags=["per-model endpoints"])

    @r.get("/m/{mid}/v1/models")
    @r.get("/m/{mid}/models")
    async def model_list(mid: str):
        if mid not in known_ids():
            return _error(404, f"unknown model '{mid}'")
        return {"object": "list", "data": [{"id": mid, "object": "model", "owned_by": "llamacpp"}]}

    @r.api_route("/m/{mid}/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    async def forward(mid: str, path: str, request: Request):
        if mid not in known_ids():
            return _error(404, f"unknown model '{mid}' - create it in llamaServe first")
        s = get_settings()
        body = await request.body()
        if body and "json" in request.headers.get("content-type", "json"):
            try:
                data = json.loads(body)
                if isinstance(data, dict):
                    data["model"] = mid  # the URL decides the model
                    body = json.dumps(data).encode()
            except ValueError:
                pass
        params = dict(request.query_params)
        if request.method == "GET":
            params["model"] = mid  # the router routes GET requests by ?model=
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROP_REQ}
        if body:
            headers["content-type"] = "application/json"
        upstream = _http().build_request(request.method, f"{s.router_url()}/{path}", params=params,
                                         headers=headers, content=body)
        try:
            resp = await _http().send(upstream, stream=True)
        except httpx.ConnectError:
            return _error(503, "the llama-server router is not running - start it in llamaServe", "unavailable_error")
        except httpx.HTTPError as e:
            return _error(502, f"router request failed: {e}", "api_error")
        out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in _DROP_RESP}
        out_headers["x-llamaserve-model"] = mid
        return StreamingResponse(resp.aiter_raw(), status_code=resp.status_code, headers=out_headers,
                                 background=BackgroundTask(resp.aclose))

    return r


async def close() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
