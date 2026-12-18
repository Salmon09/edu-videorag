"""
error_handlers.py

Small retry decorator for calls to external services (OpenAI, Pinecone,
Whisper model downloads) that can fail transiently due to rate limits,
timeouts, or flaky connections. Avoids pulling in a heavier dependency
like `tenacity` for what's fundamentally a simple backoff loop.
"""

import functools
import time
from typing import Callable, Tuple, Type

from utils.logger import get_logger

logger = get_logger(__name__)


def retry(
    exceptions: Tuple[Type[BaseException], ...] = (Exception,),
    max_attempts: int = 3,
    base_delay_seconds: float = 1.0,
    backoff_factor: float = 2.0,
):
    """
    Decorator that retries a function on the given exception types using
    exponential backoff.

    Usage:
        @retry(exceptions=(TimeoutError, ConnectionError), max_attempts=4)
        def call_pinecone(...): ...
    """

    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 1
            delay = base_delay_seconds
            while True:
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if attempt >= max_attempts:
                        logger.error(
                            f"'{func.__name__}' failed after {attempt} attempts: {exc}"
                        )
                        raise
                    logger.warning(
                        f"'{func.__name__}' failed (attempt {attempt}/{max_attempts}): {exc}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    delay *= backoff_factor
                    attempt += 1

        return wrapper

    return decorator


class PipelineError(Exception):
    """Base exception for domain-level failures raised intentionally within the pipeline
    (as opposed to unexpected exceptions from third-party libraries)."""


class TranscriptionError(PipelineError):
    """Raised when audio transcription fails or produces no usable output."""


class RetrievalError(PipelineError):
    """Raised when the RAG retriever fails to fetch or filter results."""
