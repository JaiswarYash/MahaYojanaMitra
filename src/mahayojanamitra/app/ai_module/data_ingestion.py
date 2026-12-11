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
class HuggingFaceCreditsUnavailable(HTTPException):
    """Signals that hosted Hugging Face embedding credits are unavailable."""
    def __init__(self):
        """Initializes HuggingFaceCreditsUnavailable and stores its dependencies, settings, and runtime state."""
        super().__init__(503, "Hugging Face embedding credits are unavailable. Load the documents in a new session to use local embeddings.")

class LocalHuggingFaceEmbeddings:
    """Run the small BGE model locally and reuse its downloaded weights."""

    @cached_property
    def model(self):
        """Loads and reuses the local BGE embedding model."""
        from fastembed import TextEmbedding

        logger.info(
            "loading_local_huggingface_embedding_model.",
            messag="loading model for model uses.",
            model=LOCAL_EMBEDDING_MODEL
        )
        try:
            return TextEmbedding(model_name=LOCAL_EMBEDDING_MODEL, threads=4)
        except (OSError,ValueError,RuntimeError) as exc:
            raise HTTPException(
                503, "The local embedding model could not be loaded. Its first download needs internet access."
            ) from exc
        
    def embed_document(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.passage_embed(texts,batch_siz=32)]
    
    def embed_query(self, text: list[str]) -> list[float]:
        return next(self.model.passage_embed(text)).tolist()
    
class HuggingFaceEmbedding:
    """Request sentence embeddings from the Hugging Face Inference API."""
    def __init__(self, model_name: str, token: str):
        """Initializes HuggingFaceEmbeddings and stores its dependencies, settings, and runtime state."""
        from huggingface_hub import InferenceClient
        
        client = InferenceClient(
            model=model_name, provider="hf-inference", token=token, timeout=60
        )
    def embed(self, texts: list[str]) -> list[list[float]]:
        pass