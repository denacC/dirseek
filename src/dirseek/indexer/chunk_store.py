import sqlite3
from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np

from dirseek.ai.text import search_text
from dirseek.indexer.chunker import TextChunk


def replace_document_chunks(
    conn: sqlite3.Connection,
    document_id: int,
    chunks: Sequence[TextChunk],
    vectors: np.ndarray | None,
    model_name: str | None,
    *,
    manage_transaction: bool = True,
) -> None:
    if (vectors is None) != (model_name is None):
        raise ValueError("Embeddings and the model name must be given together.")

    if model_name is not None and not model_name.strip():
        raise ValueError("The embedding model name cannot be empty.")

    if not chunks:
        raise ValueError("A document must have at least one chunk.")

    if any(
        chunk.index != index or chunk.token_count <= 0
        for index, chunk in enumerate(chunks)
    ):
        raise ValueError(
            "Chunkovi moraju imati redne indekse "
            "i pozitivan broj tokena."
        )

    if any(not chunk.text.strip() for chunk in chunks):
        raise ValueError("Chunk text cannot be empty.")

    if vectors is None:
        rows = [
            (document_id, chunk.index, chunk.token_count, None, chunk.text, None)
            for chunk in chunks
        ]
        _write_chunks(conn, document_id, rows, manage_transaction)
        return

    array = np.asarray(vectors)

    if array.ndim != 2:
        raise ValueError(
            "Embeddings must be a two-dimensional matrix."
        )

    if array.shape[0] != len(chunks):
        raise ValueError(
            "The number of embeddings must match the number of chunks."
        )

    if array.shape[1] == 0:
        raise ValueError("An embedding cannot have zero dimensions.")

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(
            "Embeddings must contain numeric values."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Embeddings must not contain NaN "
            "or infinite values."
        )

    array = np.ascontiguousarray(
        array,
        dtype=np.float32,
    )

    rows = [
        (
            document_id,
            chunk.index,
            chunk.token_count,
            model_name,
            chunk.text,
            array[index].tobytes(),
        )
        for index, chunk in enumerate(chunks)
    ]

    _write_chunks(conn, document_id, rows, manage_transaction)


def _write_chunks(
    conn: sqlite3.Connection,
    document_id: int,
    rows: list[tuple],
    manage_transaction: bool,
) -> None:
    transaction = conn if manage_transaction else nullcontext()

    with transaction:
        conn.execute(
            "DELETE FROM chunks WHERE document_id = ?",
            (document_id,),
        )

        conn.executemany(
            """
            INSERT INTO chunks (
                document_id,
                chunk_index,
                token_count,
                model_name,
                chunk_text,
                embedding,
                search_text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [(*row, search_text(row[4])) for row in rows],
        )
