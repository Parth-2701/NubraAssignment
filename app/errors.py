from __future__ import annotations


class PlannerError(Exception):
    status_code = 500
    error_type = "internal_error"
    retryable = False

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidRequestError(PlannerError):
    status_code = 400
    error_type = "invalid_request"


class IdempotencyConflictError(PlannerError):
    status_code = 409
    error_type = "idempotency_conflict"


class BudgetExceededError(PlannerError):
    status_code = 402
    error_type = "budget_exceeded"

    def __init__(self, message: str, scope: str):
        super().__init__(message)
        self.scope = scope


class RateLimitedError(PlannerError):
    status_code = 429
    error_type = "rate_limited"
    retryable = True


class ModelBusyError(RateLimitedError):
    def __init__(self, message: str, wait_s: float):
        super().__init__(message)
        self.wait_s = wait_s


class UpstreamTimeoutError(PlannerError):
    status_code = 504
    error_type = "timeout"
    retryable = True


class ProviderError(PlannerError):
    status_code = 502
    error_type = "provider_error"

    def __init__(
        self,
        message: str,
        model_id: str,
        retryable: bool,
        status: int | None = None,
        retry_after_s: float | None = None,
        *,
        category: str = "provider_error",
        post_dispatch: bool = False,
    ):
        super().__init__(message)
        self.model_id = model_id
        self.retryable = retryable
        self.status = status
        self.retry_after_s = retry_after_s
        self.category = category
        self.post_dispatch = post_dispatch


class AllModelsFailedError(PlannerError):
    status_code = 503
    error_type = "upstream_unavailable"
    retryable = True

    def __init__(self, message: str, *, status_code: int = 503, error_type: str = "upstream_unavailable"):
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


class OutputParseError(PlannerError):
    status_code = 502
    error_type = "bad_model_output"
    retryable = True
