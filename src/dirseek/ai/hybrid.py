import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dirseek.ai.keyword_search import KeywordStats, keyword_stats, phrase_documents
from dirseek.ai.text import (
    _WORD,
    CANONICAL_TERMS,
    MIN_PREFIX,
    dj_variant,
    fold,
    has_content,
    is_keyword,
    phrase_terms,
    query_terms,
)
from dirseek.indexer.code import language_matches, language_names

if TYPE_CHECKING:
    from dirseek.ai.embeddings import EmbeddingEngine
    from dirseek.ai.judge import OllamaJudge
    from dirseek.ai.reranker import Reranker

RRF_K = 60
CANDIDATES = 20
PHRASE_CANDIDATES = 100
SPELLING_SAMPLE = 50
DEFAULT_THRESHOLD = 0.05
INCIDENTAL_THRESHOLD = 0.3
LARGE_DOCUMENT_CHUNKS = 8
MIN_CONCENTRATION = 0.15
RERANK_WEIGHT = 0.7
PATH_WEIGHT = 0.5
RERANK_CHUNKS = 3
PASSAGES_PER_DOCUMENT = 4
SECOND_OPINION_CANDIDATES = 16
SECOND_OPINION_CHARS = 400
PREVIEW_CHARS = 160
SECOND_OPINION_QUERY = "Dokument na temu: {topic}"

QUOTES = str.maketrans({"„": '"', "“": '"', "”": '"', "″": '"', "«": '"', "»": '"'})
_PHRASE = re.compile(r'"([^"]*)"')
_TOKEN = re.compile(r"\S+")


@dataclass(frozen=True)
class HybridResult:
    document_id: int
    filename: str
    source_path: Path
    score: float
    best_chunk_index: int
    doc_kind: str = "text"


@dataclass
class SecondOpinionResult:
    filename: str
    source_path: str
    score: float
    preview: str


@dataclass
class DenseStats:
    document_id: int
    score: float
    best_chunk_index: int
    top_chunks: tuple[int, ...] = ()


class DenseIndex:
    def __init__(self) -> None:
        self._key: tuple | None = None
        self._documents = np.empty(0, dtype=np.int64)
        self._chunks = np.empty(0, dtype=np.int64)
        self._matrix = np.empty((0, 0), dtype=np.float32)

    @staticmethod
    def _signature(conn: sqlite3.Connection, model_name: str) -> tuple:
        row = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM chunks WHERE model_name = ? AND embedding IS NOT NULL),
                (SELECT MAX(id) FROM chunks),
                (SELECT MAX(indexed_at) FROM documents),
                (SELECT COUNT(*) FROM documents WHERE status = 'indexed')
            """,
            (model_name,),
        ).fetchone()
        return (model_name, *row)

    def load(
        self,
        conn: sqlite3.Connection,
        model_name: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = self._signature(conn, model_name)
        if key == self._key:
            return self._documents, self._chunks, self._matrix

        rows = conn.execute(
            """
            SELECT c.document_id, c.chunk_index, c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.status = 'indexed'
              AND c.model_name = ?
              AND c.embedding IS NOT NULL
            """,
            (model_name,),
        ).fetchall()

        if rows:
            matrix = np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._matrix = matrix / norms
        else:
            self._matrix = np.empty((0, 0), dtype=np.float32)
        self._documents = np.array([row["document_id"] for row in rows], dtype=np.int64)
        self._chunks = np.array([row["chunk_index"] for row in rows], dtype=np.int64)
        self._key = key
        return self._documents, self._chunks, self._matrix


def parse_query(query: str) -> tuple[str, list[list[str]]]:
    normalized = query.translate(QUOTES)
    phrases = [
        terms
        for phrase in _PHRASE.findall(normalized)
        if (terms := phrase_terms(phrase))
    ]
    clean = " ".join(normalized.replace('"', " ").split())
    return clean, phrases


def _word_spellings(conn: sqlite3.Connection, word: str) -> tuple[str, str]:
    if word.isdigit() or len(word) < MIN_PREFIX:
        return word, word
    target = dj_variant(fold(word))
    rows = conn.execute(
        """
        SELECT c.document_id, c.chunk_text
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
        LIMIT ?
        """,
        (f'"{target}"', SPELLING_SAMPLE),
    ).fetchall()
    documents: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        for candidate in _WORD.findall(row["chunk_text"] or ""):
            if dj_variant(fold(candidate)) == target:
                documents[candidate.casefold()].add(row["document_id"])

    def most_used(forms: list[str]) -> str | None:
        return max(forms, key=lambda form: (len(documents[form]), form), default=None)

    accented = most_used([form for form in documents if not form.isascii()])
    plain = most_used([form for form in documents if form.isascii() and dj_variant(form) == form])
    first = accented or plain or word
    second = plain or first
    if word[0].isupper():
        return first.capitalize(), second.capitalize()
    return first, second


def query_spellings(conn: sqlite3.Connection, query: str) -> list[str]:
    def token(match: re.Match[str], position: int) -> str:
        text = match.group(0)
        canonical = CANONICAL_TERMS.get("".join(_WORD.findall(fold(text))))
        if canonical is not None:
            return canonical
        return _WORD.sub(lambda word: _word_spellings(conn, word.group(0))[position], text)

    return list(
        dict.fromkeys(
            _TOKEN.sub(lambda match, position=position: token(match, position), query)
            for position in (0, 1)
        )
    )


def dense_stats(
    conn: sqlite3.Connection,
    query: str | list[str],
    engine: "EmbeddingEngine",
    index: DenseIndex | None = None,
) -> dict[int, DenseStats]:
    documents, chunks, matrix = (index or DenseIndex()).load(conn, engine.model_name)

    if not len(documents):
        return {}

    similarities = None
    for text in [query] if isinstance(query, str) else query:
        query_vector = np.asarray(engine.encode_query(text), dtype=np.float32)
        if matrix.shape[1] != query_vector.size:
            raise ValueError("The embedding dimension in the database does not match the model.")
        current = matrix @ (query_vector / np.linalg.norm(query_vector))
        similarities = current if similarities is None else np.maximum(similarities, current)

    per_document: dict[int, list[tuple[float, int]]] = {}
    for document_id, chunk_index, similarity in zip(
        documents.tolist(), chunks.tolist(), similarities.tolist(), strict=True
    ):
        per_document.setdefault(document_id, []).append((similarity, chunk_index))

    result = {}
    for document_id, scored in per_document.items():
        scored.sort(reverse=True)
        top = scored[0][0]
        second = scored[1][0] if len(scored) > 1 else top
        result[document_id] = DenseStats(
            document_id,
            0.8 * top + 0.2 * second,
            scored[0][1],
            tuple(chunk for _, chunk in scored[:RERANK_CHUNKS]),
        )
    return result


def _ranks(ordered: list[int]) -> dict[int, int]:
    return {document_id: rank for rank, document_id in enumerate(ordered, start=1)}


def _chunk_text(
    conn: sqlite3.Connection,
    document_id: int,
    chunk_index: int,
) -> str:
    row = conn.execute(
        "SELECT chunk_text FROM chunks WHERE document_id = ? AND chunk_index = ?",
        (document_id, chunk_index),
    ).fetchone()
    return row["chunk_text"] if row is not None and row["chunk_text"] else ""


def _document_info(conn: sqlite3.Connection, document_id: int) -> sqlite3.Row:
    return conn.execute(
        """
        SELECT d.filename, d.source_path, d.doc_kind, d.code_languages, s.root_path
        FROM documents d
        JOIN sources s ON s.id = d.source_id
        WHERE d.id = ?
        """,
        (document_id,),
    ).fetchone()


def _display_path(info: sqlite3.Row) -> str:
    try:
        return Path(info["source_path"]).relative_to(info["root_path"]).as_posix()
    except ValueError:
        return info["filename"]


def _passage_header(info: sqlite3.Row, terms: list[str]) -> str:
    languages = [
        language
        for language in (info["code_languages"] or "").split()
        if any(language_matches(language, term) for term in terms)
    ]
    if not languages:
        return _display_path(info)
    return f"{_display_path(info)}\nProgramski jezik: {language_names(languages)}"


def _is_incidental(item: KeywordStats | None) -> bool:
    return (
        item is not None
        and item.name_coverage == 0
        and item.hit_chunks > 0
        and item.total_chunks >= LARGE_DOCUMENT_CHUNKS
        and item.concentration < MIN_CONCENTRATION
    )


def _content_weight(item: KeywordStats) -> float:
    if item.total_chunks < LARGE_DOCUMENT_CHUNKS:
        return 1.0
    return min(1.0, item.concentration / MIN_CONCENTRATION)


def _is_lexical_match(item: KeywordStats | None, terms: list[str]) -> bool:
    if item is None:
        return False
    return item.name_coverage == 1.0 or (len(terms) > 1 and item.chunk_coverage == 1.0)


def _passes(item: KeywordStats | None, score: float, threshold: float, terms: list[str]) -> bool:
    if _is_incidental(item):
        return score >= max(threshold, INCIDENTAL_THRESHOLD)
    return score >= threshold or _is_lexical_match(item, terms)


def _lexical_score(item: KeywordStats | None) -> float:
    if item is None:
        return 0.0
    return max(
        item.chunk_coverage * _content_weight(item),
        item.filename_coverage,
        PATH_WEIGHT * item.name_coverage,
    )


def _phrase_matches(
    conn: sqlite3.Connection,
    phrases: list[list[str]],
    text_keyword: dict[int, KeywordStats],
) -> set[int]:
    documents = {
        row["id"]
        for row in conn.execute(
            "SELECT id FROM documents WHERE status = 'indexed' AND doc_kind = 'text'"
        )
    }
    for phrase in phrases:
        if is_keyword(phrase):
            matching = {
                document_id
                for document_id, item in text_keyword.items()
                if phrase[0] in item.terms
            }
        else:
            matching = phrase_documents(conn, phrase)
        documents &= matching
    return documents


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    engine: "EmbeddingEngine | None",
    reranker: "Reranker | None" = None,
    *,
    limit: int = 10,
    threshold: float = DEFAULT_THRESHOLD,
    candidates: int = CANDIDATES,
    dense_index: DenseIndex | None = None,
) -> list[HybridResult]:
    if not query.strip():
        raise ValueError("The query cannot be empty.")

    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("Limit must be a positive integer.")

    topic = " ".join(_PHRASE.sub(" ", query.translate(QUOTES)).replace('"', " ").split())
    query, phrases = parse_query(query)
    if not query:
        raise ValueError("The query cannot be empty.")

    single = [phrase[0] for phrase in phrases if is_keyword(phrase)]
    terms = list(dict.fromkeys([*query_terms(query), *single]))
    keyword = keyword_stats(conn, terms)
    spellings = (
        query_spellings(conn, query) if engine is not None or reranker is not None else [query]
    )
    dense = dense_stats(conn, spellings, engine, dense_index) if engine is not None else {}
    pool_size = max(candidates, limit)

    text_keyword = {
        document_id: item
        for document_id, item in keyword.items()
        if item.doc_kind == "text" and (item.coverage > 0 or item.name_coverage > 0)
    }
    keyword_order = sorted(
        text_keyword,
        key=lambda document_id: (
            -text_keyword[document_id].strength,
            text_keyword[document_id].bm25,
        ),
    )[:pool_size]
    dense_order = sorted(dense, key=lambda document_id: -dense[document_id].score)[:pool_size]

    keyword_ranks = _ranks(keyword_order)
    dense_ranks = _ranks(dense_order)

    fused = {
        document_id: sum(
            1.0 / (RRF_K + ranks[document_id])
            for ranks in (keyword_ranks, dense_ranks)
            if document_id in ranks
        )
        for document_id in set(keyword_ranks) | set(dense_ranks)
    }

    phrase_only = bool(phrases) and not has_content(topic)
    if phrases:
        matching = _phrase_matches(conn, phrases, text_keyword)
        if not matching:
            return []
        pool = sorted(
            matching,
            key=lambda document_id: (-fused.get(document_id, 0.0), document_id),
        )[: max(PHRASE_CANDIDATES, limit)]
    else:
        pool = sorted(fused, key=lambda document_id: -fused[document_id])[:pool_size]

    def _passage_chunks(document_id: int) -> list[int]:
        chunks: list[int] = []
        item = text_keyword.get(document_id)
        if item is not None and (item.chunk_coverage > 0 or document_id not in dense):
            chunks.append(item.best_chunk_index)
        chunks.append(0)
        if document_id in dense:
            chunks.extend(dense[document_id].top_chunks or (dense[document_id].best_chunk_index,))
        return list(dict.fromkeys(chunks))[:PASSAGES_PER_DOCUMENT]

    def best_chunk(document_id: int) -> int:
        if document_id in dense:
            return dense[document_id].best_chunk_index
        item = text_keyword.get(document_id)
        return item.best_chunk_index if item is not None else 0

    if reranker is None:
        scored = {document_id: fused.get(document_id, 0.0) for document_id in pool}
    else:
        passages: list[str] = []
        owners: list[int] = []
        for document_id in pool:
            header = _passage_header(_document_info(conn, document_id), terms)
            for chunk_index in _passage_chunks(document_id):
                text = _chunk_text(conn, document_id, chunk_index)
                passages.append(f"{header}\n{text}".strip())
                owners.append(document_id)

        passage_scores = np.max(
            [np.asarray(reranker.score(text, passages), dtype=np.float32) for text in spellings],
            axis=0,
        )
        rerank_scores: dict[int, float] = {}
        for document_id, score in zip(owners, passage_scores, strict=True):
            rerank_scores[document_id] = max(rerank_scores.get(document_id, 0.0), float(score))

        scored = {}
        for document_id, score in rerank_scores.items():
            item = text_keyword.get(document_id)
            if phrase_only or _passes(item, score, threshold, terms):
                scored[document_id] = (
                    RERANK_WEIGHT * score + (1 - RERANK_WEIGHT) * _lexical_score(item)
                )

    results = [
        HybridResult(
            document_id,
            info["filename"],
            Path(info["source_path"]),
            score,
            best_chunk(document_id),
        )
        for document_id, score in scored.items()
        if (info := _document_info(conn, document_id)) is not None
    ]
    results.sort(key=lambda result: (-result.score, str(result.source_path)))
    floor = min((result.score for result in results), default=1 - RERANK_WEIGHT)
    results.extend(_word_list_matches(keyword, terms, min(floor, 1 - RERANK_WEIGHT)))
    return results[:limit]


def second_opinion_topic(query: str) -> str | None:
    if parse_query(query)[1]:
        return None
    topic = " ".join(query.translate(QUOTES).replace('"', " ").split())
    return topic or None


def second_opinion(
    conn: sqlite3.Connection,
    query: str,
    engine: "EmbeddingEngine",
    judge: "OllamaJudge",
    *,
    exclude: set[str],
    score: float,
    dense_index: DenseIndex | None = None,
) -> tuple[list[SecondOpinionResult], bool]:
    topic = second_opinion_topic(query)
    if topic is None:
        return [], True

    spellings = [SECOND_OPINION_QUERY.format(topic=text) for text in query_spellings(conn, topic)]
    dense = dense_stats(conn, spellings, engine, dense_index)
    nearest = sorted(dense, key=lambda key: (-dense[key].score, key))[:SECOND_OPINION_CANDIDATES]
    candidates = [
        (document_id, info)
        for document_id in nearest
        if (info := _document_info(conn, document_id)) is not None
        and info["doc_kind"] == "text"
        and info["source_path"] not in exclude
    ]
    if not candidates:
        return [], True

    documents = []
    texts = {}
    for document_id, info in candidates:
        chunks = dict.fromkeys((dense[document_id].best_chunk_index, 0))
        texts[document_id] = [
            " ".join(_chunk_text(conn, document_id, chunk).split())[:SECOND_OPINION_CHARS]
            for chunk in chunks
        ]
        documents.append((document_id, f"{_display_path(info)}\n" + "\n".join(texts[document_id])))

    from dirseek.ai.placement import release_all

    release_all()
    judge.resume()
    relevant = judge.relevant(topic, documents)
    score = min(score, RERANK_WEIGHT * DEFAULT_THRESHOLD)
    results = [
        SecondOpinionResult(
            info["filename"],
            info["source_path"],
            score,
            texts[document_id][0][:PREVIEW_CHARS],
        )
        for document_id, info in candidates
        if document_id in relevant
    ]
    return results, not judge.paused


def _word_list_matches(
    keyword: dict[int, KeywordStats],
    terms: list[str],
    score: float,
) -> list[HybridResult]:
    matches = [
        HybridResult(
            item.document_id,
            item.filename,
            Path(item.source_path),
            score,
            0,
            item.doc_kind,
        )
        for item in keyword.values()
        if item.doc_kind == "wordlist" and terms and item.filename_coverage == 1.0
    ]
    return sorted(matches, key=lambda result: str(result.source_path))
