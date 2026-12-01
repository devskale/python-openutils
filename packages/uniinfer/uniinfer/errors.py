"""
Error handling for UniInfer.
"""
from typing import Optional

class UniInferError(Exception):
    """Base exception for all UniInfer errors."""
    pass


class ProviderError(UniInferError):
    """Error related to a provider operation."""
    def __init__(self, message: str, status_code: Optional[int] = None, response_body: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class AuthenticationError(ProviderError):
    """Authentication error with a provider."""
    pass


class RateLimitError(ProviderError):
    """Rate limit error from a provider."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        response_body: Optional[str] = None,
        quota_metric: Optional[str] = None,
        quota_limit: Optional[int] = None,
        retry_after: Optional[float] = None,
    ):
        super().__init__(message, status_code, response_body)
        self.quota_metric = quota_metric
        self.quota_limit = quota_limit
        self.retry_after = retry_after


class TimeoutError(ProviderError):
    """Timeout error from a provider."""
    pass


class InvalidRequestError(ProviderError):
    """Invalid request error."""
    pass


def format_wait(seconds: float) -> str:
    """Human-readable wait for a retry_after budget ("90s", "45m", "17h").

    Used in error messages where a bare second count ("60534s") is unreadable.
    """
    seconds = max(1, int(seconds))
    if seconds < 90:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 129600:
        hours, rem = divmod(seconds, 3600)
        return f"{hours}h" if rem < 1800 else f"{hours}h{rem // 60}m"
    return f"{seconds / 3600:.0f}h"


def map_provider_error(provider_name: str, original_error: Exception, status_code: Optional[int] = None, response_body: Optional[str] = None, retry_after: Optional[float] = None) -> ProviderError:
    """
    Map a provider-specific error to a UniInfer error.
    
    Args:
        provider_name (str): The name of the provider.
        original_error (Exception): The original error.
        status_code (Optional[int]): The HTTP status code from the provider.
        response_body (Optional[str]): The raw response body from the provider.
        
    Returns:
        ProviderError: A standardized UniInfer error.
    """
    error_message = str(original_error).lower()
    # str(httpx.ReadTimeout()) is often "" — classify by class name too, so a
    # timeout never surfaces as a bare "provider error: " with no cause.
    error_class = type(original_error).__name__.lower()

    # Common authentication errors
    if status_code == 401 or any(term in error_message for term in ["authentication", "auth", "unauthorized", "api key", "401"]):
        return AuthenticationError(f"{provider_name} authentication error: {str(original_error)}", status_code, response_body)
    
    # Rate limit errors
    if status_code == 429 or any(term in error_message for term in ["rate limit", "ratelimit", "too many requests", "429"]):
        return RateLimitError(f"{provider_name} rate limit error: {str(original_error)}", status_code, response_body, retry_after=retry_after)
    
    # Timeout errors — message text OR exception class (httpx timeout strs are empty)
    if (status_code in [408, 504]
            or "timeout" in error_class
            or any(term in error_message for term in ["timeout", "timed out"])):
        return TimeoutError(
            f"{provider_name} timeout error: upstream sent nothing within the wait budget "
            f"({type(original_error).__name__}: {str(original_error) or 'no detail'})",
            status_code, response_body)
    
    # Invalid request errors
    if status_code == 400 or any(term in error_message for term in ["invalid", "validation", "bad request", "400", "not supported", "not a chat model", "not found"]):
        return InvalidRequestError(f"{provider_name} invalid request: {str(original_error)}", status_code, response_body)
    
    # Internal routing or library bugs
    if any(term in error_message for term in ["stopiteration", "runtimeerror", "coroutine raised", "stopiteration"]):
         return UniInferError(f"{provider_name} library or routing error: {str(original_error)}")

    # Default to generic provider error
    return ProviderError(f"{provider_name} error: {str(original_error)}", status_code, response_body)
