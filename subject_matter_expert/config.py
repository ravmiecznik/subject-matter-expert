"""Runtime paths and ingest knobs, overridable via environment variables."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("SME_DATA", PROJECT_ROOT / "data"))
DB_PATH = DATA_DIR / "index.sqlite3"

# The web app hosts many subjects at once: DATA_ROOT/<subject>/index.sqlite3.
DATA_ROOT = Path(os.environ.get("SME_DATA_ROOT", PROJECT_ROOT / "data"))
DOCUMENTS_DIR = Path(os.environ.get("SME_DOCUMENTS", PROJECT_ROOT / "documents"))
INDEX_FILENAME = "index.sqlite3"

# Optional default so `ingest` can be run without arguments.
DEFAULT_SOURCE = os.environ.get("SME_SOURCE")

EMBEDDING_MODEL = os.environ.get("SME_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

# Chunk sizing is measured in whitespace-separated words. Code tokenizes far
# denser than prose, so 320 words keeps most chunks inside the 512-token window
# of the default embedding model instead of being silently truncated.
CHUNK_TARGET_WORDS = int(os.environ.get("SME_CHUNK_WORDS", "320"))
CHUNK_OVERLAP_WORDS = int(os.environ.get("SME_CHUNK_OVERLAP", "64"))

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".adoc"}
PDF_SUFFIXES = {".pdf"}
DOCX_SUFFIXES = {".docx"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | PDF_SUFFIXES | DOCX_SUFFIXES
