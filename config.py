import os
import time
import shutil
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from pydantic import validator, Field
from pydantic_settings import BaseSettings

class Config(BaseSettings):
    # Google Drive
    GDRIVE_FOLDER_URL: str
    DOWNLOAD_FOLDER: str = "./downloaded_pdfs"

    # Elasticsearch
    ELASTICSEARCH_URL: str = "http://localhost:9200"
    ELASTICSEARCH_USERNAME: Optional[str] = None
    ELASTICSEARCH_PASSWORD: Optional[str] = None
    ELASTICSEARCH_API_KEY: Optional[str] = None
    ELASTICSEARCH_CA_CERTS: Optional[str] = None

    # ELSER (mandatory)
    ELSER_MODEL_ID: str = ".elser_model_2"
    ELSER_PIPELINE_NAME: str = "pdf_elser_pipeline"
    INDEX_NAME: str = "my_pdf_documents"

    # Embeddings
    SENTENCE_TRANSFORMER_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    LLM_MODEL_NAME: str = "mistralai/Mistral-7B-Instruct-v0.1"
    # Chunking
    CHUNK_SIZE: int = 300      # ~ tokens
    CHUNK_OVERLAP: int = 50

    # gdown
    USE_QUIET_MODE: bool = False

    model_config = {"env_file": ".env", "case_sensitive": True, "extra": "allow"}
