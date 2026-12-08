from __future__ import annotations
import io
import hashlib
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass, replace
from threading import Lock
from pathlib import Path
from functools import cached_property
from typing import Protocol
from fastapi import HTTPException, UploadFile
from structlog import get_logger
from src.mahayojanamitra.app.config.config import Settings
from src.mahayojanamitra.app.utils.custom_logger import LOGGER_NAME

SUPPORTED = {".pdf", ".docx", ".txt", ".html", ".htm"}
LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
PDF_PARSE = Lock()
logger = get_logger(LOGGER_NAME)

class Embedder(Protocol):
    """Protocol for document and query vector-generation providers."""
    def embed_document(self, texts: list[str]) -> list[list[float]]:
        """Creates embedding vectors for a list of document passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Creates an embedding vector for one search query."""
        ...