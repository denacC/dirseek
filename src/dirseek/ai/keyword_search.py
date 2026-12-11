import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from dirseek.ai.text import (
    _WORD,
    fold,
    fts_near,
    fts_phrase,
    fts_token,
    matches_term,
    word_matches,
)
from dirseek.indexer.code import language_matches

NEAR_WINDOW = 12
PATH_STRENGTH = 0.15


@dataclass
class KeywordStats:
    document_id: int
    filename: str
    source_path: str
    doc_kind: str
    coverage: float = 0.0
    chunk_coverage: float = 0.0
    near: bool = False
    filename_coverage: float = 0.0
    path_coverage: float = 0.0
    name_coverage: float = 0.0
    bm25: float = 0.0
    best_chunk_index: int = 0
    hit_chunks: int = 0
    total_chunks: int = 0
    terms: set[str] = field(default_factory=set)

    @property
    def concentration(self) -> float:
        return self.hit_chunks / self.total_chunks if self.total_chunks else 0.0

    @property
    def strength(self) -> float:
        return (
            self.chunk_coverage
            + 0.5 * self.near
            + 0.3 * self.filename_coverage
            + PATH_STRENGTH * self.path_coverage
            + 0.2 * self.coverage
        )


def _match_chunks(conn: sqlite3.Connection, fts_query: str) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT
            c.id AS chunk_id,
            c.chunk_index,
            d.id AS document_id,
            d.filename,
            d.source_path,
            d.doc_kind,
            bm25(chunks_fts) AS score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE chunks_fts MATCH ?
          AND d.status = 'indexed'
        """,
        (fts_query,),
    ).fetchall()


def folder_words(source_path: str, root_path: str) -> str:
    try:
        parts = Path(source_path).parent.relative_to(root_path).parts
    except ValueError:
        return ""
    return " ".join(parts)


def _contains_sequence(words: list[str], terms: list[str]) -> bool:
    return any(
        all(word_matches(word, term) for word, term in zip(words[start:], terms, strict=False))
        for start in range(len(words) - len(terms) + 1)
    )


def phrase_documents(conn: sqlite3.Connection, terms: list[str]) -> set[int]:
    if not terms:
        return set()

    found = {row["document_id"] for row in _match_chunks(conn, fts_phrase(terms))}
    for row in conn.execute(
        """
        SELECT d.id, d.filename, d.source_path, s.root_path
        FROM documents d
        JOIN sources s ON s.id = d.source_id
        WHERE d.status = 'indexed'
        """
    ):
        names = (row["filename"].rsplit(".", 1)[0], folder_words(row["source_path"], row["root_path"]))
        if any(_contains_sequence(_WORD.findall(fold(name)), terms) for name in names):
            found.add(row["id"])
    return found


def keyword_stats(
    conn: sqlite3.Connection,
    terms: list[str],
) -> dict[int, KeywordStats]:
    if not terms:
        return {}

    stats: dict[int, KeywordStats] = {}
    chunk_terms: dict[int, set[str]] = {}
    chunk_info: dict[int, tuple[int, int]] = {}
    doc_terms: dict[int, set[str]] = {}

    def entry(row: sqlite3.Row) -> KeywordStats:
        return stats.setdefault(
            row["document_id"],
            KeywordStats(
                row["document_id"],
                row["filename"],
                row["source_path"],
                row["doc_kind"],
            ),
        )

    for term in terms:
        for row in _match_chunks(conn, fts_token(term)):
            entry(row)
            chunk_terms.setdefault(row["chunk_id"], set()).add(term)
            chunk_info[row["chunk_id"]] = (row["document_id"], row["chunk_index"])
            doc_terms.setdefault(row["document_id"], set()).add(term)

    chunk_bm25 = {
        row["chunk_id"]: float(row["score"])
        for row in _match_chunks(conn, " OR ".join(fts_token(term) for term in terms))
    }

    if len(terms) > 1:
        for row in _match_chunks(conn, fts_near(terms, NEAR_WINDOW)):
            entry(row).near = True

    best: dict[int, tuple[float, float]] = {}
    for chunk_id, found in chunk_terms.items():
        document_id, chunk_index = chunk_info[chunk_id]
        item = stats[document_id]
        coverage = len(found) / len(terms)
        bm25 = chunk_bm25.get(chunk_id, 0.0)
        key = (coverage, -bm25)
        if document_id not in best or key > best[document_id]:
            best[document_id] = key
            item.chunk_coverage = coverage
            item.bm25 = bm25
            item.best_chunk_index = chunk_index

    for chunk_id, found in chunk_terms.items():
        item = stats[chunk_info[chunk_id][0]]
        if len(found) / len(terms) == item.chunk_coverage:
            item.hit_chunks += 1

    for row in conn.execute(
        """
        SELECT id AS document_id, filename, source_path, doc_kind, code_languages
        FROM documents
        WHERE status = 'indexed' AND code_languages IS NOT NULL AND code_languages != ''
        """
    ):
        languages = row["code_languages"].split()
        hits = {
            term
            for term in terms
            if any(language_matches(language, term) for language in languages)
        }
        if hits:
            entry(row)
            doc_terms.setdefault(row["document_id"], set()).update(hits)

    for document_id, found in doc_terms.items():
        stats[document_id].coverage = len(found) / len(terms)
        stats[document_id].terms = found

    for row in conn.execute(
        """
        SELECT d.id AS document_id, d.filename, d.source_path, d.doc_kind, s.root_path
        FROM documents d
        JOIN sources s ON s.id = d.source_id
        WHERE d.status = 'indexed'
        """
    ):
        name = row["filename"].rsplit(".", 1)[0]
        folders = folder_words(row["source_path"], row["root_path"])
        in_name = {term for term in terms if matches_term(name, term)}
        in_path = {term for term in terms if folders and matches_term(folders, term)}
        if in_name or in_path:
            item = entry(row)
            item.filename_coverage = len(in_name) / len(terms)
            item.path_coverage = len(in_path) / len(terms)
            item.name_coverage = len(in_name | in_path) / len(terms)
            item.terms = item.terms | in_name | in_path

    totals = dict(
        conn.execute("SELECT document_id, COUNT(*) FROM chunks GROUP BY document_id").fetchall()
    )
    for document_id, item in stats.items():
        item.total_chunks = totals.get(document_id, 0)

    return stats
