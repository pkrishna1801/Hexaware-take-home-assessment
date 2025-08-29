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
    GDRIVE_FOLDER_URL: str = Field(..., description="Google Drive folder URL to monitor")
    DOWNLOAD_FOLDER: str = Field(default="./downloaded_pdfs", description="Local folder to download PDFs")

    # Elasticsearch Connection
    ELASTICSEARCH_URL: str = Field(default="http://localhost:9200", description="Elasticsearch cluster URL")
    ELASTICSEARCH_USERNAME: Optional[str] = Field(default=None, description="Elasticsearch username (optional)")
    ELASTICSEARCH_PASSWORD: Optional[str] = Field(default=None, description="Elasticsearch password (optional)")
    ELASTICSEARCH_API_KEY: Optional[str] = Field(default=None, description="Elasticsearch API key (optional)")
    ELASTICSEARCH_CA_CERTS: Optional[str] = Field(default=None, description="Path to CA certificate file")
    
    # SSL/TLS Settings
    ELASTICSEARCH_VERIFY_CERTS: bool = Field(default=True, description="Verify SSL certificates")
    ELASTICSEARCH_USE_SSL: bool = Field(default=False, description="Use SSL connection")

    # ELSER Configuration (mandatory)
    ELSER_MODEL_ID: str = Field(default=".elser_model_2", description="ELSER model identifier")
    ELSER_PIPELINE_NAME: str = Field(default="pdf_elser_pipeline", description="ELSER ingest pipeline name")
    INDEX_NAME: str = Field(default="pdf_documents_hybrid", description="Elasticsearch index name")

    # Embeddings Configuration
    SENTENCE_TRANSFORMER_MODEL: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", 
        description="Sentence transformer model for embeddings"
    )
    EMBEDDING_DIMENSION: int = Field(default=384, description="Embedding vector dimension")

    # Document Processing
    CHUNK_SIZE: int = Field(default=300, ge=50, le=2000, description="Chunk size in tokens")
    CHUNK_OVERLAP: int = Field(default=50, ge=0, le=200, description="Chunk overlap in tokens")
    
    # Processing Settings
    MAX_RETRIES: int = Field(default=3, ge=1, description="Maximum retry attempts for failed operations")
    RETRY_DELAY: float = Field(default=1.0, ge=0.1, description="Delay between retries in seconds")
    BATCH_SIZE: int = Field(default=10, ge=1, description="Batch size for processing documents")

    # Logging
    LOG_LEVEL: str = Field(default="INFO", description="Logging level (DEBUG, INFO, WARNING, ERROR)")
    LOG_FILE: Optional[str] = Field(default=None, description="Log file path (optional)")

    # gdown Configuration
    USE_QUIET_MODE: bool = Field(default=False, description="Use quiet mode for gdown")
    GDRIVE_OUTPUT_FORMAT: str = Field(default="pdf", description="Expected file format from Google Drive")

    # Performance Settings
    ENABLE_PARALLEL_PROCESSING: bool = Field(default=True, description="Enable parallel document processing")
    MAX_WORKERS: Optional[int] = Field(default=None, ge=1, description="Maximum worker threads (None for auto)")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "allow",
        "validate_default": True
    }

    @validator('CHUNK_OVERLAP')
    def overlap_must_be_less_than_size(cls, v, values):
        if 'CHUNK_SIZE' in values and v >= values['CHUNK_SIZE']:
            raise ValueError('CHUNK_OVERLAP must be less than CHUNK_SIZE')
        return v

    @validator('DOWNLOAD_FOLDER')
    def create_download_folder(cls, v):
        """Ensure download folder exists"""
        Path(v).mkdir(parents=True, exist_ok=True)
        return v

    @validator('LOG_LEVEL')
    def validate_log_level(cls, v):
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if v.upper() not in valid_levels:
            raise ValueError(f'LOG_LEVEL must be one of: {valid_levels}')
        return v.upper()

    def get_elasticsearch_auth(self) -> Optional[Tuple[str, str]]:
        """Get Elasticsearch authentication tuple if credentials are provided"""
        if self.ELASTICSEARCH_USERNAME and self.ELASTICSEARCH_PASSWORD:
            return (self.ELASTICSEARCH_USERNAME, self.ELASTICSEARCH_PASSWORD)
        return None

    def setup_logging(self) -> None:
        """Configure logging based on settings"""
        log_config = {
            'level': getattr(logging, self.LOG_LEVEL),
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            'datefmt': '%Y-%m-%d %H:%M:%S'
        }
        
        if self.LOG_FILE:
            log_config['filename'] = self.LOG_FILE
        
        logging.basicConfig(**log_config)

    @property
    def elasticsearch_config(self) -> Dict[str, Any]:
        """Get complete Elasticsearch configuration dictionary"""
        config = {
            'hosts': [self.ELASTICSEARCH_URL],
            'verify_certs': self.ELASTICSEARCH_VERIFY_CERTS,
            'use_ssl': self.ELASTICSEARCH_USE_SSL
        }
        
        # Add authentication
        if self.ELASTICSEARCH_API_KEY:
            config['api_key'] = self.ELASTICSEARCH_API_KEY
        elif auth := self.get_elasticsearch_auth():
            config['basic_auth'] = auth
        
        # Add CA certs if provided
        if self.ELASTICSEARCH_CA_CERTS:
            config['ca_certs'] = self.ELASTICSEARCH_CA_CERTS
            
        return config

