import os
import time
import shutil
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple

@dataclass
class DocumentMetadata:
    file_id: str
    filename: str
    mime_type: str
    size: int
    created_time: str
    modified_time: str
    drive_path: str = ""
    page_count: int = 0
    processing_time: float = 0.0
    error_message: str = ""


@dataclass
class TextChunk:
    content: str
    chunk_id: str
    document_id: str
    page_number: int
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)