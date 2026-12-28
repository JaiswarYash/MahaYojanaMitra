"""Session-scoped indexing and hybrid document retrieval."""

from __future__ import annotations
import hashlib
import sqlite3
from dataclasses import asdict, replace
from datetime import datetime
from math import isfinite
from time import monotonic
from threading import Lock
from fastapi import HTTPException
from structlog import get_logger
from mahayojanamitra.app.config.config import Settings
from mahayojanamitra.app.utils.custom_logger import LOGGER_NAME
from mahayojanamitra.app.ai_module.data_ingestion import (
    Embedder,
    HuggingFaceCreditsUnavailable,
    LOCAL_EMBEDDING_MODEL,
    LocalHuggingFaceEmbeddings,
    ParsedDocument,
    chunk_pages,
    parse_bytes,
)

logger = get_logger(LOGGER_NAME)
LOCAL_EMBEDDING_PROFILE = f"huggingface-local-fastembed:{LOCAL_EMBEDDING_MODEL}"

# class
# intialiation function
# create chunk index function
