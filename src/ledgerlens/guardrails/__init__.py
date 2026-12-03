"""Input and output checks: injection, PII, moderation, citation validity, numeric grounding."""


class Refusal(Exception):
    """A request the service declines on purpose (not an error): a code for traces and metrics, a message for the
    user, and the HTTP status the API will map it to."""

    def __init__(self, code: str, message: str, http: int = 200):
        super().__init__(message)
        self.code, self.message, self.http = code, message, http
