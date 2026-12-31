"""Session-scoped indexing and hybrid document retrieval."""

from __future__ import annotations
import hashlib
import sqlite3
from dataclasses import asdict, replace
from datetime import datetime
from math import isfinite
from time import monotonic
from cachetools import TTLCache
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
from app.ai_module.lexical_index import LexicalIndex, reciprocal_rank_fusion
from app.ai_module.reranking import create_reranker
from app.services.session_storage import IndexedDocument, SessionManifest, SessionStorage

logger = get_logger(LOGGER_NAME)
LOCAL_EMBEDDING_PROFILE = f"huggingface-local-fastembed:{LOCAL_EMBEDDING_MODEL}"

class IndexServices:
    """Owns knoweldge based indexs, source preview and ranked retrievals"""
    def __init__(self, warehouse:SessionStorage , embedder:Embedder, settings:Settings):
        self.warehouse = warehouse
        self.embedder = embedder
        self.local_embedding = LocalHuggingFaceEmbeddings()
        self.settings = settings
        self._chroma = None
        self._client_lock = Lock()
        self._search_cache = TTLCache(maxsize=128,ttl=300)
        self.search_cache_lock = Lock()
        self.rerank = create_reranker(settings)
        settings._try_rerank_at = 0.0

