"""The UI's HTTP client for the API: Server-Sent Events from /ask/stream, feedback, readiness."""
import json
from collections.abc import Iterator

import httpx

from ledgerlens import config


class APIError(Exception):
    def __init__(self, status: int, message: str, retry_after: str | None = None):
        super().__init__(message)
        self.status, self.message, self.retry_after = status, message, retry_after


def parse_sse(lines) -> Iterator[dict]:
    """SSE text lines -> {"event", "data"} (data JSON-decoded). Comment lines (": ping") are skipped."""
    event, data = None, []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if event is not None:
                yield {"event": event, "data": json.loads("\n".join(data)) if data else {}}
            event, data = None, []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if event is not None:
        yield {"event": event, "data": json.loads("\n".join(data)) if data else {}}


class Client:
    def __init__(self, api_key: str, base_url: str = config.API_URL, transport: httpx.BaseTransport | None = None,
                 email: str | None = None):
        """email: the signed-in account the UI acts for (UI_AUTH=google; api_key is then the UI's provisioner key)."""
        headers = {"X-API-Key": api_key} | ({"X-User-Email": email} if email else {})
        self.http = httpx.Client(base_url=base_url, headers=headers, transport=transport,
                                 timeout=httpx.Timeout(120, connect=5))

    def _raise(self, r: httpx.Response) -> None:
        if r.status_code >= 400:
            r.read()
            try:
                body = r.json()
                msg = body.get("detail") or body.get("answer") or r.text
            except ValueError:
                msg = r.text
            raise APIError(r.status_code, str(msg), r.headers.get("Retry-After"))

    def stream(self, question: str, mode: str = "auto", history: list[dict] | None = None) -> Iterator[dict]:
        """The answer's events as they arrive. Raises APIError before the stream (401, 422, 429, 503).
        history: the earlier turns, [{"question", "answer"}] oldest first (follow-ups are rewritten by the API)."""
        body = {"question": question, "mode": mode} | ({"history": history} if history else {})
        with self.http.stream("POST", "/ask/stream", json=body) as r:
            self._raise(r)
            yield from parse_sse(r.iter_lines())

    def feedback(self, trace_id: str, rating: str, comment: str = "") -> None:
        self._raise(self.http.post("/feedback", json={"trace_id": trace_id, "rating": rating, "comment": comment}))

    def me(self) -> dict:
        """The caller's limits and today's spend."""
        r = self.http.get("/me")
        self._raise(r)
        return r.json()

    def ready(self) -> dict | None:
        try:
            r = self.http.get("/ready", timeout=3)
        except httpx.HTTPError:
            return None
        return r.json() if r.status_code == 200 else None
