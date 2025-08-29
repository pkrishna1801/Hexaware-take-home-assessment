
import os
import time
import shutil
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime

import fitz  # PyMuPDF
import gdown
import numpy as np
from tqdm import tqdm
from pydantic_settings import BaseSettings
from elasticsearch import Elasticsearch, helpers
from elasticsearch.exceptions import ConnectionError, TransportError
from sentence_transformers import SentenceTransformer
from config import Config
from models import DocumentMetadata, TextChunk 

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.FileHandler("ingest.log"), logging.StreamHandler()],
)
logger = logging.getLogger("GdownManager")

class ESManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = self._init_client()
        self.encoder = SentenceTransformer(cfg.SENTENCE_TRANSFORMER_MODEL)

    def _init_client(self) -> Elasticsearch:
        from urllib.parse import urlparse

        u = urlparse(self.cfg.ELASTICSEARCH_URL)
        es_cfg: Dict[str, Any] = {
            "hosts": [{"host": u.hostname or "localhost", "port": u.port or 9200, "scheme": u.scheme or "http"}],
            "request_timeout": 60,
            "retry_on_timeout": True,
            "max_retries": 3,
            "verify_certs": False,
            "ssl_show_warn": False,
        }
        if self.cfg.ELASTICSEARCH_API_KEY:
            es_cfg["api_key"] = self.cfg.ELASTICSEARCH_API_KEY
        elif self.cfg.ELASTICSEARCH_USERNAME and self.cfg.ELASTICSEARCH_PASSWORD:
            es_cfg["basic_auth"] = (self.cfg.ELASTICSEARCH_USERNAME, self.cfg.ELASTICSEARCH_PASSWORD)

        es = Elasticsearch(**es_cfg)
        if not es.ping():
            raise ConnectionError(f"Cannot reach Elasticsearch at {self.cfg.ELASTICSEARCH_URL}")

        # license check for ML
        try:
            lic = es.license.get()
            ltype = lic.get("license", {}).get("type", "unknown")
            logger.info(f"Elasticsearch license: {ltype}")
            if ltype in {"basic", "oss"}:
                raise RuntimeError("ELSER requires ML license (start a trial).")
        except Exception as e:
            raise RuntimeError(f"License check failed: {e}")
        return es

    def ensure_elser_model(self):
        # Install (if needed) and deploy ELSER model
        try:
            models = self.client.ml.get_trained_models()
            ids = [m["model_id"] for m in models.get("trained_model_configs", [])]
            if self.cfg.ELSER_MODEL_ID not in ids:
                logger.info(f"Installing ELSER model: {self.cfg.ELSER_MODEL_ID}")
                self.client.ml.put_trained_model(
                    model_id=self.cfg.ELSER_MODEL_ID, body={"input": {"field_names": ["text_field"]}}
                )
                time.sleep(5)

            # Deploy if not started
            stats = self.client.ml.get_trained_models_stats(model_id=self.cfg.ELSER_MODEL_ID)
            state = stats["trained_model_stats"][0].get("deployment_stats", {}).get("state", "not_deployed")
            if state != "started":
                logger.info("Starting ELSER deployment...")
                try:
                    self.client.ml.start_trained_model_deployment(
                        model_id=self.cfg.ELSER_MODEL_ID, number_of_allocations=1, threads_per_allocation=1
                    )
                except Exception as e:
                    if "already started" not in str(e).lower():
                        raise
                # wait until started
                for _ in range(60):
                    s = self.client.ml.get_trained_models_stats(model_id=self.cfg.ELSER_MODEL_ID)
                    st = s["trained_model_stats"][0].get("deployment_stats", {}).get("state", "")
                    if st == "started":
                        break
                    time.sleep(2)
                logger.info("ELSER deployment ready.")
        except Exception as e:
            raise RuntimeError(f"ELSER setup failed: {e}")

    def ensure_pipeline(self):
        body = {
            "processors": [
                {"inference": {"model_id": self.cfg.ELSER_MODEL_ID, "input_output": [
                    {"input_field": "content", "output_field": "elser_embedding"}
                ]}}
            ]
        }
        try:
            self.client.ingest.get_pipeline(id=self.cfg.ELSER_PIPELINE_NAME)
            logger.info(f"Pipeline exists: {self.cfg.ELSER_PIPELINE_NAME}")
        except Exception:
            self.client.ingest.put_pipeline(id=self.cfg.ELSER_PIPELINE_NAME, body=body)
            logger.info(f"Created pipeline: {self.cfg.ELSER_PIPELINE_NAME}")

    def ensure_index(self):
        mapping = {
            "settings": {
                "index": {"number_of_shards": 1, "number_of_replicas": 0, "default_pipeline": self.cfg.ELSER_PIPELINE_NAME}
            },
            "mappings": {
                "_source": {"excludes": ["elser_embedding"]},
                "properties": {
                    "content": {"type": "text"},
                    "elser_embedding": {"type": "sparse_vector"},
                    "dense_embedding": {"type": "dense_vector", "dims": self.cfg.EMBEDDING_DIMENSION, "similarity": "cosine"},
                    "document_id": {"type": "keyword"},
                    "chunk_id": {"type": "keyword"},
                    "filename": {"type": "keyword"},
                    "drive_url": {"type": "keyword"},
                    "page_number": {"type": "integer"},
                    "chunk_index": {"type": "integer"},
                    "created_time": {"type": "date"},
                    "modified_time": {"type": "date"},
                    "metadata": {"type": "object"},
                    "file_size": {"type": "long"},
                    "page_count": {"type": "integer"},
                },
            },
        }
        if self.client.indices.exists(index=self.cfg.INDEX_NAME):
            logger.info(f"Index exists: {self.cfg.INDEX_NAME}")
            return
        self.client.indices.create(index=self.cfg.INDEX_NAME, body=mapping)
        logger.info(f"Created index: {self.cfg.INDEX_NAME}")

    def index_chunks(self, chunks: List[TextChunk], meta: DocumentMetadata):
        if not chunks:
            logger.warning(f"No chunks for {meta.filename}")
            return

        texts = [c.content for c in chunks]
        embeddings = self.encoder.encode(texts, show_progress_bar=False, convert_to_numpy=True, batch_size=32)

        actions = []
        for c, emb in zip(chunks, embeddings):
            actions.append(
                {
                    "_index": self.cfg.INDEX_NAME,
                    "_id": c.chunk_id,
                    "_source": {
                        "content": c.content,
                        "dense_embedding": emb.astype(np.float32).tolist(),
                        "document_id": c.document_id,
                        "chunk_id": c.chunk_id,
                        "filename": meta.filename,
                        "page_number": c.page_number,
                        "chunk_index": c.chunk_index,
                        "created_time": meta.created_time,
                        "modified_time": meta.modified_time,
                        "file_size": meta.size,
                        "page_count": meta.page_count,
                        "metadata": c.metadata,
                        # optional: drive_url if you have it
                    },
                }
            )
        ok, fail = 0, 0
        for success, info in helpers.parallel_bulk(self.client, actions, chunk_size=25, thread_count=2, request_timeout=120):
            ok += int(success)
            fail += int(not success)
        logger.info(f"Indexed chunks → success: {ok}, failed: {fail}")
        self.client.indices.refresh(index=self.cfg.INDEX_NAME)



