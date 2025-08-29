import os
import time
import shutil
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime

import gdown

from models import DocumentMetadata, TextChunk 
from config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.FileHandler("ingest.log"), logging.StreamHandler()],
)
logger = logging.getLogger("GdownManager")

class GdownManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.download_folder = Path(cfg.DOWNLOAD_FOLDER)
        self.download_folder.mkdir(parents=True, exist_ok=True)

    def download_folder_contents(self) -> List[Path]:
        logger.info(f"Downloading from Drive folder: {self.cfg.GDRIVE_FOLDER_URL}")
        files = gdown.download_folder(
            url=self.cfg.GDRIVE_FOLDER_URL,
            output=str(self.download_folder),
            quiet=self.cfg.USE_QUIET_MODE,
            use_cookies=False,
            remaining_ok=True,
        ) or []
        pdfs: List[Path] = []
        for f in files:
            p = Path(f)
            if p.suffix.lower() == ".pdf":
                pdfs.append(p)
            else:
                # clean up non-PDFs that gdown might write (like .ipynb_checkpoints)
                try:
                    p.unlink()
                except Exception:
                    pass
        logger.info(f"Found {len(pdfs)} PDFs")
        return pdfs

    def read_bytes(self, path: str) -> bytes:
        with open(path, "rb") as fh:
            return fh.read()

    def cleanup(self):
        if self.download_folder.exists():
            shutil.rmtree(self.download_folder, ignore_errors=True)
            logger.info(f"Cleaned downloads: {self.download_folder}")

