import sqlite3

import numpy as np


def load_document_embeddings(conn: sqlite3.Connection, document_id: int) -> np.ndarray:
    rows = conn.execute(
        "SELECT embedding FROM chunks WHERE document_id = ? AND embedding IS NOT NULL"
        " ORDER BY chunk_index",
        (document_id,),
    ).fetchall()
    if not rows:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
