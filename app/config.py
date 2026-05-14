import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROK_API_KEY: str = os.getenv("GROK_API_KEY", "")
    GROK_BASE_URL: str = os.getenv("GROK_BASE_URL", "https://api.x.ai/v1")
    GROK_MODEL: str = os.getenv("GROK_MODEL", "grok-3")
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", "./data"))
    DOCS_DIR: Path = Path(os.getenv("DOCS_DIR", "./data/docs"))
    EXTRACTED_DIR: Path = Path(os.getenv("EXTRACTED_DIR", "./data/extracted"))
    FAISS_INDEX_DIR: Path = Path(os.getenv("FAISS_INDEX_DIR", "./data/faiss_index"))
    EDIT_DB_PATH: Path = Path(os.getenv("EDIT_DB_PATH", "./data/edits.db"))
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    TOP_K_CHUNKS: int = int(os.getenv("TOP_K_CHUNKS", "5"))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    @classmethod
    def ensure_dirs(cls):
        for d in [cls.DATA_DIR, cls.DOCS_DIR, cls.EXTRACTED_DIR, cls.FAISS_INDEX_DIR]:
            d.mkdir(parents=True, exist_ok=True)

config = Config()
config.ensure_dirs()