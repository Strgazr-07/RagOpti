"""
Structured logging configuration for RAG Pipeline Optimizer.
All services import `get_logger(__name__)` instead of using print().
"""

import logging
import sys
import os


def configure_logging() -> None:
    """Call once at application startup (in main.py lifespan)."""
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt, datefmt))

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers if called multiple times
    if not root.handlers:
        root.addHandler(handler)

    # Quieten noisy third-party libraries
    for noisy in ("httpx", "httpcore", "qdrant_client", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger.  Usage: logger = get_logger(__name__)"""
    return logging.getLogger(name)
