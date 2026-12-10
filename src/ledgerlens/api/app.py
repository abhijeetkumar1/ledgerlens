"""FastAPI service over ledgerlens.service.Service.

Run: uv run ledgerlens serve [--port 8000] [--workers 1]          (LLM_PROVIDER=stub: no OpenAI calls at all)

Endpoints
  GET  /health        liveness: the process is up (never touches a dependency)
  GET  /ready         readiness: index loaded, models warm, breaker states. 503 while starting (a load balancer only
                      routes traffic here once ready)
  POST /ask           JSON in, JSON out; refusals carry their status (403 access, 422 input, 429 limits). Optional
                      `history`: the conversation so far, [{question, answer}] oldest first: a follow-up is
                      rewritten into a standalone question (`standalone_question` in the response). Nothing is kept
                      between requests: the client owns the conversation
  POST /ask/stream    Server-Sent Events: meta, rewrite?, route, step*, sources, token*, reset?, checks, done | error
  POST /feedback      thumbs up/down (+ comment) on a trace_id
  GET  /me            the caller's limits and today's spend
  GET  /metrics       Prometheus text format
Auth: header X-API-Key -> a user (USERS_FILE, else users.example.json: demo keys): ticker allowlist, requests/min,
$/day. The rate limit is checked before any work (429 + Retry-After). Accounts: a "provisioner" key (the UI's) plus
X-User-Email acts as that signed-in account, with the account's own limits (platform.accounts).
Streaming: once the stream has started the status is 200, so later refusals and failures arrive as `error` events.
A client that disconnects cancels its request (Service.stream).
"""
import json
import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from ledgerlens import config
from ledgerlens.guardrails.input import MAX_QUESTION_CHARS
from ledgerlens.platform import retention, telemetry
from ledgerlens.platform.access import User, load_users
from ledgerlens.platform.accounts import AccountDisabled, Accounts
from ledgerlens.service import Service

log = logging.getLogger("ledgerlens.api")


class Turn(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_CHARS)
    answer: str = Field(default="", max_length=20_000)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    mode: Literal["auto", "pipeline", "agent"] = "auto"
    # only the last few turns are used (query.followup.MAX_TURNS); more are accepted, so a client can send its window
    history: list[Turn] = Field(default_factory=list, max_length=20)

    def turns(self) -> list[dict]:
        return [t.model_dump() for t in self.history]


class FeedbackIn(BaseModel):
    trace_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=2000)


def users_file() -> Path:
    if config.USERS_FILE:
        return Path(config.USERS_FILE)
    if config.ENV == "production":  # `ledgerlens serve` refuses earlier; this covers other launchers
        raise RuntimeError("LEDGERLENS_ENV=production needs USERS_FILE (no demo keys in production)")
    log.warning("USERS_FILE not set: using users.example.json (public demo keys)")
    return config.ROOT / "users.example.json"


def default_service() -> Service:
    from ledgerlens.answer.pipeline import build_pipeline
    svc = Service(build_pipeline(), users=load_users(users_file()))
    if any(u.provisioner for u in svc.users.values()):  # a UI that signs people in: they get accounts
        svc.accounts = Accounts()
    return svc


def create_app(make_service: Callable[[], Service] = default_service) -> FastAPI:
    state: dict = {"ready": False}

    def start() -> None:
        # the index, reranker and embedder load in the background: /health answers at once, /ready once loaded
        t = time.perf_counter()
        try:
            svc = make_service()
            svc.warmup()
            state.update(svc=svc, ready=True, startup_s=round(time.perf_counter() - t, 2))
        except (Exception, SystemExit) as e:  # reported by /ready; the process stays up to say so. SystemExit too:
            # the retriever raises it for an empty or half-ingested index, and it would end this thread silently
            log.exception("startup failed")
            state["error"] = f"{type(e).__name__}: {str(e)[:300]}"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        threading.Thread(target=start, daemon=True, name="startup").start()
        stop = threading.Event()
        if config.TRACE_RETENTION_DAYS > 0:  # delete old request logs now and daily (platform.retention)
            threading.Thread(target=retention.run_daily, args=(stop, log.info), daemon=True, name="retention").start()
        yield
        stop.set()
        telemetry.flush()

    app = FastAPI(title="LedgerLens", version="0.5", lifespan=lifespan)

    def svc() -> Service:
        if not state["ready"]:
            raise HTTPException(503, state.get("error") or "starting up")
        return state["svc"]

    Svc = Annotated[Service, Depends(svc)]

    def current_user(s: Svc, x_api_key: Annotated[str | None, Header()] = None,
                     x_user_email: Annotated[str | None, Header()] = None) -> User:
        u = s.user(x_api_key)
        if u is None:
            raise HTTPException(401, "missing or invalid X-API-Key")
        if x_user_email is None:
            return u
        try:
            return s.account(u, x_user_email)
        except PermissionError as e:
            raise HTTPException(403, str(e)) from None
        except AccountDisabled:
            raise HTTPException(403, "this account is disabled") from None
        except ValueError as e:
            raise HTTPException(422, f"X-User-Email: {e}") from None

    def rate_limited(user: Annotated[User, Depends(current_user)], s: Svc) -> User:
        wait = s.admit(user)
        if wait:
            telemetry.REQUESTS.labels("none", "rate_limited").inc()
            raise HTTPException(429, f"rate limit: {user.rpm:g} requests/minute",
                                headers={"Retry-After": str(int(wait) + 1)})
        return user

    Caller = Annotated[User, Depends(current_user)]
    Admitted = Annotated[User, Depends(rate_limited)]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(s: Svc):
        return {"ready": True, "startup_s": state["startup_s"], **s.health()}

    @app.post("/ask")
    def ask(body: AskIn, user: Admitted, s: Svc):
        # a plain `def`: FastAPI runs it in a worker thread, the blocking pipeline doesn't block the event loop
        r = s.ask(body.question, user, body.mode, history=body.turns())
        return JSONResponse(r.to_dict(), status_code=r.http)

    @app.post("/ask/stream")
    async def ask_stream(body: AskIn, user: Admitted, s: Svc):
        events = s.stream(body.question, user, body.mode, body.turns())

        async def sse():
            try:
                while (ev := await anyio.to_thread.run_sync(next, events, None)) is not None:
                    yield {"event": ev["event"], "data": json.dumps(ev["data"], default=str)}
            finally:
                events.close()  # the client left (or the stream ended): cancels the request at its next event

        # ping: keeps proxies from closing an idle connection during retrieval and agent steps
        return EventSourceResponse(sse(), ping=10)

    @app.post("/feedback")
    def feedback(body: FeedbackIn, user: Caller, s: Svc):
        s.feedback(body.trace_id, user, body.rating, body.comment)
        return {"ok": True}

    @app.get("/me")
    def me(user: Caller, s: Svc):
        return s.usage(user)

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(telemetry.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
