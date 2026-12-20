import os
import sqlite3

from pathlib import Path
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]
DB = Path(os.getenv("FAIRLEND_DATA_DIR") or ROOT / "runtime") / "predictions.db"

@contextmanager
def connection():

    DB.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB, timeout=30)
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
