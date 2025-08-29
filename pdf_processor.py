import os
import time
import shutil
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime

import gdown
from config import Config
import fitz  # PyMuPDF
from models import DocumentMetadata, TextChunk 

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.FileHandler("ingest.log"), logging.StreamHandler()],
)
logger = logging.getLogger("PDFProcessor")

class PDFProcessor:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def extract_text_chunks(self, pdf_bytes: bytes, meta: DocumentMetadata) -> List[TextChunk]:
        chunks: List[TextChunk] = []
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        meta.page_count = len(doc)
        target_words = int(self.cfg.CHUNK_SIZE * 0.75)
        overlap_words = int(self.cfg.CHUNK_OVERLAP * 0.75)
        step = max(1, target_words - overlap_words)

        for pno in range(len(doc)):
            text = doc.load_page(pno).get_text()
            if not text.strip():
                continue
            words = text.split()
            for i in range(0, len(words), step):
                chunk_words = words[i : i + target_words]
                if not chunk_words:
                    continue
                chunk_text = " ".join(chunk_words)
                cidx = i // step
                cid = f"{meta.file_id}_p{pno+1}_c{cidx}"
                chunks.append(
                    TextChunk(
                        content=chunk_text,
                        chunk_id=cid,
                        document_id=meta.file_id,
                        page_number=pno + 1,
                        chunk_index=cidx,
                        metadata={
                            "word_count": len(chunk_words),
                            "char_count": len(chunk_text),
                            "estimated_tokens": int(len(chunk_words) * 1.33),
                        },
                    )
                )
        doc.close()
        logger.info(f"Extracted {len(chunks)} chunks from {meta.filename}")
        return chunks
