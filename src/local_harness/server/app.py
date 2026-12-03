"""Starlette HTTP surface for the session server.

  GET    /                                           -> the web client (single-page app)
  GET    /manifest.webmanifest, /icon.svg            -> add-to-home-screen assets
  POST   /session                 {task, preset?}   -> {run_id}
  POST   /session                 {goal: {condition, cap?, verify?, verify_timeout?,
                                   judge_model?, mode?, fields?}, preset?}
                                                    -> {run_id, goal, seq} (a new session for a goal)
  POST   /session/plan             {task, n?}        -> {candidates: [{text, score}]}
  POST   /session/{id}/message     {content, preset?}-> {run_id, queued} (queued: a goal is
                                                       running; it opens the goal's next round)
  POST   /session/{id}/interrupt                     -> {interrupted: bool}
  POST   /session/{id}/permission  {request_id, approved} -> {resolved: bool}
  POST   /session/{id}/goal       {action?: set|pause|resume|clear, condition?, ...}
                                                    -> {run_id, goal, seq} (409 if it doesn't fit)
  GET    /session/{id}/goal                          -> {run_id, goal} (goal is null when none)
  GET    /session/{id}/events      [?replay=0]       -> SSE stream of events
  GET    /sessions                                   -> [{run_id, task, status, ...}]
  DELETE /session/{id}                               -> {deleted: true}
  GET    /health                                     -> capability report
  POST   /connect                  {url?, model?}    -> health payload (repoint the
                                                       upstream and re-probe; empty
                                                       body = re-probe current)

The events stream is the OpenCode-style bus: every client that opens it observes
the same live session (catch-up from seq 0, then live), and the SSE `event:` field
carries the harness event type so a thin client can render without guessing.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Awaitable, Callable

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

from ..events.bus import TERMINAL
from .sessions import GoalConflict, SessionManager
from .webui import icon_svg, index_html, manifest_json


def _sse(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


# The goal settings a request body may carry (agent/goal.py goal_set_payload).
GOAL_OPTIONS = ("cap", "verify", "verify_timeout", "judge_model", "mode", "fields")


def _goal_options(body: dict) -> dict:
    return {k: body[k] for k in GOAL_OPTIONS if body.get(k) is not None}


def create_server_app(
    manager: SessionManager,
    *,
    health: dict | Callable[[], dict] | None = None,
    on_startup: Callable[[], Awaitable[None]] | None = None,
    connect: Callable[..., Awaitable[dict]] | None = None,
) -> Starlette:
    async def start_session(request: Request):
        body = await request.json()
        goal = body.get("goal")
        if goal is not None:  # a new session for a goal
            if not isinstance(goal, dict):
                return JSONResponse({"error": "goal must be an object"}, status_code=400)
            try:
                run_id = manager.start_goal(
                    goal.get("condition"),
                    preset=body.get("preset"),
                    code_mode=body.get("code_mode"),
                    **_goal_options(goal),
                )
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            return JSONResponse(
                {
                    "run_id": run_id,
                    "goal": manager.goal_summary(run_id),
                    "seq": manager.last_seq(run_id),
                }
            )
        task = body.get("task", "")
        if not task:
            return JSONResponse({"error": "missing task"}, status_code=400)
        return JSONResponse(
            {
                "run_id": manager.start(
                    task, preset=body.get("preset"), code_mode=body.get("code_mode")
                )
            }
        )

    async def send_message(request: Request):
        run_id = request.path_params["run_id"]
        body = await request.json()
        queued = manager.goal_running(run_id)  # if so, it waits for the goal's next round
        try:
            manager.send(
                run_id,
                body.get("content", ""),
                preset=body.get("preset"),
                code_mode=body.get("code_mode"),
            )
        except KeyError:
            return JSONResponse({"error": "unknown run"}, status_code=404)
        return JSONResponse({"run_id": run_id, "queued": queued})

    async def plan_route(request: Request):
        body = await request.json()
        task = body.get("task", "")
        if not task:
            return JSONResponse({"error": "missing task"}, status_code=400)
        candidates = await manager.plan(task, n=body.get("n", 4))
        return JSONResponse({"candidates": candidates})

    async def interrupt(request: Request):
        run_id = request.path_params["run_id"]
        return JSONResponse({"interrupted": manager.interrupt(run_id)})

    async def permission(request: Request):
        body = await request.json()
        request_id = body.get("request_id", "")
        resolved = manager.resolve_permission(request_id, bool(body.get("approved")))
        return JSONResponse({"resolved": resolved})

    async def goal_route(request: Request):
        run_id = request.path_params["run_id"]
        if request.method == "GET":
            if manager.bus.log.run(run_id) is None:
                return JSONResponse({"error": "unknown run"}, status_code=404)
            return JSONResponse({"run_id": run_id, "goal": manager.goal_summary(run_id)})
        body = json.loads(await request.body() or b"{}")
        if not isinstance(body, dict):
            return JSONResponse({"error": "the body must be an object"}, status_code=400)
        try:
            summary = await manager.goal(
                run_id,
                body.get("action") or "set",
                condition=body.get("condition"),
                preset=body.get("preset"),
                code_mode=body.get("code_mode"),
                **_goal_options(body),
            )
        except KeyError:
            return JSONResponse({"error": "unknown run"}, status_code=404)
        except GoalConflict as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return JSONResponse({"run_id": run_id, "goal": summary, "seq": manager.last_seq(run_id)})

    async def events(request: Request):
        run_id = request.path_params["run_id"]
        replay = request.query_params.get("replay", "1") != "0"
        # Stop the stream after a terminal event only if the client asked for a
        # one-shot follow; default keeps it open so follow-up turns keep streaming.
        stop_on = TERMINAL if request.query_params.get("once") == "1" else None

        async def gen():
            async for ev in manager.stream(run_id, replay=replay, stop_on=stop_on):
                yield _sse(
                    ev.type, {"seq": ev.seq, "payload": ev.payload, "created_at": ev.created_at}
                )

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def sessions(request: Request):
        return JSONResponse(manager.sessions())

    async def delete_session(request: Request):
        manager.delete(request.path_params["run_id"])
        return JSONResponse({"deleted": True})

    async def health_route(request: Request):
        payload = health() if callable(health) else (health or {"status": "ok"})
        return JSONResponse(payload)

    async def connect_route(request: Request):
        if connect is None:
            return JSONResponse(
                {"error": "this server has no reconfigurable upstream"},
                status_code=501,
            )
        body = json.loads(await request.body() or b"{}")
        return JSONResponse(await connect(body.get("url"), body.get("model")))

    async def index(request: Request):
        return HTMLResponse(index_html())

    async def manifest(request: Request):
        # served so "add to home screen" opens the client standalone on a phone
        return Response(manifest_json(), media_type="application/manifest+json")

    async def icon(request: Request):
        return Response(icon_svg(), media_type="image/svg+xml")

    @asynccontextmanager
    async def lifespan(app):
        if on_startup is not None:
            await on_startup()
        yield

    return Starlette(
        routes=[
            Route("/", index, methods=["GET"]),
            Route("/manifest.webmanifest", manifest, methods=["GET"]),
            Route("/icon.svg", icon, methods=["GET"]),
            Route("/session", start_session, methods=["POST"]),
            Route("/session/plan", plan_route, methods=["POST"]),
            Route("/session/{run_id}/message", send_message, methods=["POST"]),
            Route("/session/{run_id}/interrupt", interrupt, methods=["POST"]),
            Route("/session/{run_id}/permission", permission, methods=["POST"]),
            Route("/session/{run_id}/goal", goal_route, methods=["GET", "POST"]),
            Route("/session/{run_id}/events", events, methods=["GET"]),
            Route("/session/{run_id}", delete_session, methods=["DELETE"]),
            Route("/sessions", sessions, methods=["GET"]),
            Route("/health", health_route, methods=["GET"]),
            Route("/connect", connect_route, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
