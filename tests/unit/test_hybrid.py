from pathlib import Path

import numpy as np
import pytest

from dirseek.ai.hybrid import (
    DEFAULT_THRESHOLD,
    DenseIndex,
    dense_stats,
    hybrid_search,
    query_spellings,
    second_opinion,
    second_opinion_topic,
)
from dirseek.ai.keyword_search import keyword_stats
from dirseek.ai.text import fold, matches_term, phrase_terms, query_terms, search_text, stem
from dirseek.db import init_db
from dirseek.indexer.chunk_store import replace_document_chunks
from dirseek.indexer.chunker import TextChunk

MODEL = "fake-model"


class FakeEngine:
    model_name = MODEL

    def encode_query(self, query):
        vector = np.zeros(4, dtype=np.float32)
        vector[0] = 1.0
        return vector


class KeywordReranker:
    def __init__(self, needle):
        self.needle = needle
        self.seen = []

    def score(self, query, passages):
        self.seen.extend(passages)
        return np.array([0.9 if self.needle in p else 0.01 for p in passages], dtype=np.float32)


@pytest.fixture
def conn(tmp_path):
    connection = init_db(tmp_path / "db.sqlite")
    connection.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
    yield connection
    connection.close()


def add_document(conn, filename, chunks, vectors=None, doc_kind="text"):
    document_id = conn.execute(
        """
        INSERT INTO documents (
            source_id, source_path, filename, extension, size_bytes,
            mtime_ns, status, indexed_at, doc_kind
        ) VALUES (1, ?, ?, '.txt', 1, 1, 'indexed', 'now', ?)
        """,
        (f"/x/{filename}", Path(filename).name, doc_kind),
    ).lastrowid
    if chunks:
        replace_document_chunks(
            conn,
            document_id,
            [TextChunk(i, text, len(text.split())) for i, text in enumerate(chunks)],
            None if vectors is None else np.asarray(vectors, dtype=np.float32),
            None if vectors is None else MODEL,
        )
    return document_id


def test_query_terms_fold_stem_and_drop_stopwords():
    assert fold("Računarske MREŽE đak") == "racunarske mreze dak"
    assert stem("racunarske") == "racunar"
    assert stem("mreze") == "mrez"
    assert query_terms("Recepti za kolače") == ["recept", "kolac"]
    assert query_terms("za") == ["za"]


def test_keyword_stats_measure_coverage_and_proximity(conn):
    together = add_document(conn, "mreze.txt", ["Računarske mreže koriste TCP protokol."])
    apart = add_document(
        conn,
        "spisak.txt",
        ["računarski " + "riječ " * 30, "mrežni " + "riječ " * 30],
    )

    stats = keyword_stats(conn, query_terms("računarske mreže"))

    assert stats[together].chunk_coverage == 1.0
    assert stats[together].near
    assert stats[together].filename_coverage == 0.5
    assert stats[apart].coverage == 1.0
    assert stats[apart].chunk_coverage == 0.5
    assert not stats[apart].near


def test_hybrid_returns_nothing_when_reranker_rejects_all(conn):
    add_document(conn, "mreze.txt", ["Računarske mreže i TCP"], [[1, 0, 0, 0]])
    add_document(conn, "sql.txt", ["SQL baze podataka"], [[0, 1, 0, 0]])

    reranker = KeywordReranker("kolač")

    assert hybrid_search(conn, "Recepti za kolače", FakeEngine(), reranker) == []
    assert reranker.seen


def test_hybrid_keeps_relevant_and_orders_by_reranker(conn):
    add_document(conn, "a.txt", ["Python programiranje"], [[1, 0, 0, 0]])
    add_document(conn, "mreze.txt", ["Računarske mreže i TCP"], [[0, 1, 0, 0]])

    results = hybrid_search(conn, "računarske mreže", FakeEngine(), KeywordReranker("mreže"))

    assert [result.filename for result in results] == ["mreze.txt"]


def test_word_lists_only_match_by_filename(conn):
    add_document(conn, "rjecnik.txt", [], doc_kind="wordlist")
    add_document(conn, "mreze.txt", ["Računarske mreže"], [[1, 0, 0, 0]])

    by_name = hybrid_search(conn, "rječnik", FakeEngine(), KeywordReranker("§"))
    by_content = hybrid_search(conn, "mreže", None, None)

    assert [r.filename for r in by_name] == ["rjecnik.txt"]
    assert by_name[0].doc_kind == "wordlist"
    assert "rjecnik.txt" not in [r.filename for r in by_content]


def test_hybrid_works_without_embeddings(conn):
    add_document(conn, "mreze.txt", ["Računarske mreže i TCP"])

    results = hybrid_search(conn, "mreže", None, None)

    assert [result.filename for result in results] == ["mreze.txt"]


class FixedReranker:
    def __init__(self, scores):
        self.scores = scores

    def score(self, query, passages):
        return np.array(
            [next(v for k, v in self.scores.items() if k in p) for p in passages],
            dtype=np.float32,
        )


def test_absolute_threshold_drops_weak_documents_next_to_strong_match(conn):
    add_document(conn, "algebra.pdf", ["Iskazna algebra"], [[1, 0, 0, 0]])
    add_document(conn, "upute.txt", ["Upute za rad"], [[0, 1, 0, 0]])
    reranker = FixedReranker({"algebra": 0.97, "upute": 0.015})

    results = hybrid_search(conn, "iskazna algebra", FakeEngine(), reranker)

    assert [result.filename for result in results] == ["algebra.pdf"]


def test_parse_query_extracts_required_terms():
    from dirseek.ai.hybrid import parse_query

    assert parse_query('"Java" programski jezik') == ("Java programski jezik", [["java"]])
    assert parse_query("„Računarske mreže“ TCP") == ("Računarske mreže TCP", [["racunar", "mrez"]])
    assert parse_query('"programiranje u Pythonu"') == (
        "programiranje u Pythonu",
        [["programir", "u", "python"]],
    )
    assert parse_query('"2026" ispit') == ("2026 ispit", [["2026"]])
    assert parse_query("bez navodnika") == ("bez navodnika", [])


def test_quoted_term_keeps_every_document_that_mentions_it_within_limit(conn):
    add_document(conn, "wp.pdf", ["Java je programski jezik"], [[1, 0, 0, 0]])
    add_document(conn, "rac.odt", ["Aplikacija u JavaFX okruženju"], [[0, 1, 0, 0]])
    add_document(conn, "setup.md", ["Postavite JAVA_HOME varijablu"], [[0, 0, 1, 0]])
    add_document(conn, "upute.txt", ["Programski jezik C i programiranje"], [[1, 0, 0, 0]])
    reranker = FixedReranker(
        {"Java je": 0.9, "JavaFX": 0.02, "JAVA_HOME": 0.001, "Programski jezik C": 0.4}
    )

    results = hybrid_search(conn, '"Java"', FakeEngine(), reranker)
    limited = hybrid_search(conn, '"Java"', FakeEngine(), reranker, limit=2)

    assert [result.filename for result in results] == ["wp.pdf", "rac.odt", "setup.md"]
    assert [result.filename for result in limited] == ["wp.pdf", "rac.odt"]


def test_quoted_term_excludes_documents_without_it(conn):
    add_document(conn, "kod.txt", ["Java primjer"], [[1, 0, 0, 0]])
    add_document(conn, "skripta.txt", ["Python primjer"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"Java": 0.02, "Python": 0.95})

    results = hybrid_search(conn, '"Java"', FakeEngine(), reranker)
    missing = hybrid_search(conn, '"Kotlin"', FakeEngine(), reranker)

    assert [result.filename for result in results] == ["kod.txt"]
    assert missing == []


def test_detected_code_language_matches_query(conn):
    code = add_document(conn, "kod.txt", ["public class Main { }"], [[0, 1, 0, 0]])
    add_document(conn, "biljeske.txt", ["Bilješke o kafi"], [[0, 0, 1, 0]])
    conn.execute("UPDATE documents SET code_languages = 'java' WHERE id = ?", (code,))
    reranker = KeywordReranker("Programski jezik: Java")

    stats = keyword_stats(conn, query_terms("Java"))
    quoted = hybrid_search(conn, '"Java"', FakeEngine(), reranker)
    plain = hybrid_search(conn, "Java programski jezik", FakeEngine(), reranker)

    assert stats[code].terms == {"java"}
    assert [result.filename for result in quoted] == ["kod.txt"]
    assert [result.filename for result in plain] == ["kod.txt"]


def test_quoted_phrase_requires_words_together_and_in_order(conn):
    add_document(conn, "mreze.txt", ["Uvod u računarske mreže i protokole"], [[1, 0, 0, 0]])
    add_document(conn, "obrnuto.txt", ["Mreže koje koristi računarski centar"], [[1, 0, 0, 0]])
    add_document(conn, "razdvojeno.txt", ["Računarske nauke. Socijalne mreže."], [[1, 0, 0, 0]])
    add_document(conn, "racunarske mreze skripta.pdf", ["Sadržaj predmeta"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"Uvod": 0.01, "Mreže koje": 0.9, "nauke": 0.9, "Sadržaj": 0.01})

    results = hybrid_search(conn, '"računarske mreže"', FakeEngine(), reranker)

    assert sorted(result.filename for result in results) == [
        "mreze.txt",
        "racunarske mreze skripta.pdf",
    ]


def test_phrase_keeps_short_words_exact(conn):
    add_document(conn, "a.txt", ["programiranje u Pythonu"], [[1, 0, 0, 0]])
    add_document(conn, "b.txt", ["programiranje uz Python"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"u Pythonu": 0.01, "uz Python": 0.01})

    results = hybrid_search(conn, '"programiranje u Pythonu"', FakeEngine(), reranker)

    assert [result.filename for result in results] == ["a.txt"]


def test_quoted_sentence_requires_every_word_in_order(conn):
    add_document(conn, "tacno.txt", ["Danas: ja koristim Visual Studio Code svaki dan."], [[1, 0, 0, 0]])
    add_document(conn, "oblik.txt", ["Mi koristimo Visual Studio Code u timu."], [[1, 0, 0, 0]])
    add_document(conn, "redoslijed.txt", ["Code koristim, Visual Studio ja."], [[1, 0, 0, 0]])
    reranker = FixedReranker({"Danas": 0.01, "timu": 0.9, "Code koristim": 0.9})

    results = hybrid_search(conn, '"Ja koristim Visual Studio Code"', FakeEngine(), reranker)

    assert [result.filename for result in results] == ["tacno.txt"]


def test_quoted_number_matches_exact_number(conn):
    add_document(conn, "rok.txt", ["Ispitni rok 2026. godine"], [[1, 0, 0, 0]])
    add_document(conn, "sifra.txt", ["Šifra predmeta 20261"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"rok": 0.5, "Šifra": 0.5})

    results = hybrid_search(conn, '"2026"', FakeEngine(), reranker)

    assert [result.filename for result in results] == ["rok.txt"]


def test_keyword_with_topic_drops_clearly_unrelated_mentions(conn):
    add_document(conn, "kurs.txt", ["Java programiranje i klase"], [[1, 0, 0, 0]])
    add_document(conn, "projekat.txt", ["Aplikacija u JavaFX"], [[0.85, 0.53, 0, 0]])
    add_document(conn, "ostrvo.txt", ["Putovanje na ostrvo Java"], [[0, 1, 0, 0]])
    reranker = FixedReranker({"klase": 0.6, "JavaFX": 0.3, "ostrvo": 0.01})

    with_topic = hybrid_search(conn, '"Java" programski jezik', FakeEngine(), reranker)
    keyword_only = hybrid_search(conn, '"Java"', FakeEngine(), reranker)

    assert sorted(result.filename for result in with_topic) == ["kurs.txt", "projekat.txt"]
    assert len(keyword_only) == 3


def test_fold_handles_dj_and_programming_languages():
    assert fold("Uređaj, uredjaj, ĐORĐE, Django, adjust") == "uredaj, uredjaj, dorde, django, adjust"
    assert fold("C# i C++17 ili .NET") == " csharp  i  cpp 17 ili  dotnet "
    assert fold("abc# a++ example.net") == "abc# a++ example.net"
    assert query_terms("C# projekat") == ["csharp", "projekat"]
    assert query_terms("gdje je uređaj") == ["uredaj"]


def test_short_terms_match_whole_words_only(conn):
    c_doc = add_document(conn, "c.txt", ["Programski jezik C i pokazivači"])
    other = add_document(conn, "cache.txt", ["Cache memorija i CPU"])

    stats = keyword_stats(conn, query_terms("C pokazivači"))

    assert stats[c_doc].chunk_coverage == 1.0
    assert other not in stats
    assert matches_term("moj c projekat", "c")
    assert not matches_term("cache", "c")


def test_search_without_diacritics_finds_dj(conn):
    add_document(conn, "popis_stvari.txt", ["Novi električni uređaj u kuhinji"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"uređaj": 0.0086})

    for query in ('"uređaj"', '"uredaj"', '"uredjaj"'):
        results = hybrid_search(conn, query, FakeEngine(), reranker)
        assert [result.filename for result in results] == ["popis_stvari.txt"], query


def test_csharp_query_matches_csharp_text(conn):
    add_document(conn, "biljeske.md", ["Projekat u C# sa .NET okruženjem"], [[1, 0, 0, 0]])
    add_document(conn, "cache.txt", ["Cache projekat"], [[0, 1, 0, 0]])

    stats = keyword_stats(conn, query_terms("C# projekat"))

    assert {stats[key].filename: stats[key].chunk_coverage for key in stats} == {
        "biljeske.md": 1.0,
        "cache.txt": 0.5,
    }


def test_weak_best_result_keeps_low_absolute_score(conn):
    add_document(conn, "katalog.md", ["Dijagnoza kataloga i alat za analizu"], [[1, 0, 0, 0]])
    add_document(conn, "ispit.pdf", ["Pitanja za ispit"], [[0, 1, 0, 0]])
    reranker = FixedReranker({"Dijagnoza": 0.015, "Pitanja": 0.005})

    results = hybrid_search(conn, "alat za analizu", FakeEngine(), reranker)

    assert [result.filename for result in results] == ["katalog.md"]
    assert results[0].score == pytest.approx(0.7 * 0.015 + 0.3)


def test_single_word_needs_semantic_match_unless_quoted(conn):
    add_document(conn, "katalog.md", ["Dijagnoza kataloga i alat za analizu"], [[1, 0, 0, 0]])
    add_document(conn, "uputstvo.txt", ["Kako koristiti alat"], [[0, 1, 0, 0]])
    reranker = FixedReranker({"Dijagnoza": 0.015, "Kako": 0.4})

    plain = hybrid_search(conn, "alat", FakeEngine(), reranker)
    quoted = hybrid_search(conn, '"alat"', FakeEngine(), reranker)

    assert [result.filename for result in plain] == ["uputstvo.txt"]
    assert plain[0].score == pytest.approx(0.7 * 0.4 + 0.3)
    assert [result.filename for result in quoted] == ["uputstvo.txt", "katalog.md"]


def test_single_word_finds_related_documents_without_the_word(conn):
    add_document(conn, "ispit.pdf", ["Primjer testa iz poslovanja", "Obračun PDV-a i marže"],
                 [[0, 1, 0, 0], [0, 0, 1, 0]])
    add_document(conn, "kafa.txt", ["Kako skuhati kafu"], [[0, 0, 0, 1]])
    reranker = FixedReranker({"Primjer testa": 0.08, "PDV": 0.02, "kafu": 0.001})

    results = hybrid_search(conn, "ekonomija", FakeEngine(), reranker)

    assert [result.filename for result in results] == ["ispit.pdf"]
    assert results[0].score == pytest.approx(0.7 * 0.08)


def test_reranker_always_sees_first_chunk(conn):
    vectors = [[0, 0, 0, 1], [1, 0, 0, 0], [0.9, 0.1, 0, 0], [0.8, 0.2, 0, 0], [0.7, 0.3, 0, 0]]
    add_document(conn, "dug.pdf", [f"Dio {index}" for index in range(5)], vectors)
    reranker = KeywordReranker("§")

    hybrid_search(conn, "nešto", FakeEngine(), reranker)

    assert reranker.seen == ["dug.pdf\nDio 0", "dug.pdf\nDio 1", "dug.pdf\nDio 2", "dug.pdf\nDio 3"]


def test_strong_semantic_match_passes_threshold_without_keywords(conn):
    add_document(conn, "osnove.pdf", ["Uvod u TCP/IP i rutiranje"], [[1, 0, 0, 0]])
    add_document(conn, "kolaci.txt", ["Pita od jabuka"], [[0, 1, 0, 0]])
    reranker = FixedReranker({"TCP": 0.8, "Pita": 0.04})

    results = hybrid_search(conn, "računarske mreže", FakeEngine(), reranker)

    assert [result.filename for result in results] == ["osnove.pdf"]
    assert results[0].score == pytest.approx(0.56)


def test_multiword_lexical_exception_needs_terms_in_one_chunk(conn):
    add_document(conn, "zajedno.txt", ["Plavi slon šeta"], [[1, 0, 0, 0]])
    add_document(
        conn,
        "razdvojeno.txt",
        ["Plavi kamen " + "riječ " * 30, "Slon u zoo vrtu " + "riječ " * 30],
        [[1, 0, 0, 0], [1, 0, 0, 0]],
    )
    reranker = FixedReranker({"Plavi slon": 0.001, "Plavi kamen": 0.001, "Slon u zoo": 0.001})

    results = hybrid_search(conn, "plavi slon", FakeEngine(), reranker)

    assert [result.filename for result in results] == ["zajedno.txt"]


def test_full_filename_match_is_lexical_exception(conn):
    add_document(conn, "projekat_apollo.txt", ["Plan misije"], [[1, 0, 0, 0]])
    add_document(conn, "drugo.txt", ["Nešto drugo"], [[0, 1, 0, 0]])
    reranker = FixedReranker({"Plan": 0.001, "Nešto": 0.001})

    results = hybrid_search(conn, "apollo", FakeEngine(), reranker)

    assert [result.filename for result in results] == ["projekat_apollo.txt"]
    assert results[0].score == pytest.approx(0.7 * 0.001 + 0.3)


def test_folder_names_are_matched_with_lower_weight(conn):
    in_folder = add_document(
        conn,
        "podfolder_baze_podataka/biljeske.txt",
        ["SQL indeksi i normalizacija tabela"],
        [[0, 1, 0, 0]],
    )
    add_document(conn, "kurs.txt", ["Baze podataka i SQL"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"SQL indeksi": 0.01, "Baze podataka": 0.01})

    stats = keyword_stats(conn, query_terms("baze podataka"))
    results = hybrid_search(conn, "baze podataka", FakeEngine(), reranker)

    assert stats[in_folder].path_coverage == 1.0
    assert stats[in_folder].filename_coverage == 0.0
    assert stats[in_folder].name_coverage == 1.0
    assert [result.filename for result in results] == ["kurs.txt", "biljeske.txt"]
    assert results[1].score == pytest.approx(0.7 * 0.01 + 0.3 * 0.5)


def test_reranker_sees_relative_path(conn):
    add_document(conn, "baze/biljeske.txt", ["SQL indeksi"], [[1, 0, 0, 0]])
    reranker = KeywordReranker("baze/biljeske.txt\nSQL")

    results = hybrid_search(conn, "sql indeksi", FakeEngine(), reranker)

    assert [result.filename for result in results] == ["biljeske.txt"]
    assert reranker.seen == ["baze/biljeske.txt\nSQL indeksi"]


def test_quoted_phrase_accepts_inflected_words(conn):
    add_document(conn, "pravni_1.txt", ["Ugovor o radu se zaključuje pismeno"], [[1, 0, 0, 0]])
    add_document(conn, "pravni_2.txt", ["Ugovori o radu sadrže platu"], [[1, 0, 0, 0]])
    add_document(conn, "ugovori_o_radu.txt", ["Prilog"], [[1, 0, 0, 0]])
    add_document(conn, "pravni_3.txt", ["Ugovor o djelu nije isto"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"Ugovor o radu": 0.9, "Ugovori": 0.8, "Prilog": 0.01, "djelu": 0.5})

    results = hybrid_search(conn, '"ugovor o radu"', FakeEngine(), reranker)

    assert phrase_terms("ugovor o radu") == ["ugovor", "o", "radu"]
    assert [result.filename for result in results] == [
        "pravni_1.txt",
        "pravni_2.txt",
        "ugovori_o_radu.txt",
    ]


def test_phrase_with_topic_applies_reranker_threshold(conn):
    add_document(conn, "pravni_1.txt", ["Ugovor o radu: plata i zaposlenik"], [[1, 0, 0, 0]])
    add_document(conn, "pravni_4.txt", ["Ovaj ugovor o radu stoji dok pečemo pitu"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"plata": 0.92, "pitu": 0.0185})

    with_topic = hybrid_search(conn, "„ugovor o radu“ plata zaposlenik", FakeEngine(), reranker)
    phrase_only = hybrid_search(conn, '"ugovor o radu"', FakeEngine(), reranker)

    assert [result.filename for result in with_topic] == ["pravni_1.txt"]
    assert [result.filename for result in phrase_only] == ["pravni_1.txt", "pravni_4.txt"]


def test_limit_is_strict_and_bounds_reranked_pool(conn):
    for index in range(30):
        add_document(conn, f"ugovor_{index:02}.txt", ["Ugovor o radu"], [[1, 0, 0, 0]])
    reranker = KeywordReranker("Ugovor")

    one = hybrid_search(conn, '"ugovor o radu"', FakeEngine(), reranker, limit=1)
    assert len(one) == 1
    assert len(reranker.seen) == 30

    reranker.seen.clear()
    plain = hybrid_search(conn, "ugovor o radu", FakeEngine(), reranker, limit=1)
    assert len(plain) == 1
    assert len(reranker.seen) == 20

    reranker.seen.clear()
    many = hybrid_search(conn, "ugovor o radu", FakeEngine(), reranker, limit=25)
    assert len(many) == 25
    assert len(reranker.seen) == 25


def test_word_lists_come_after_content_matches_and_respect_limit(conn):
    add_document(conn, "rjecnik.txt", [], doc_kind="wordlist")
    add_document(conn, "o_rjecniku.txt", ["Rječnik bosanskog jezika"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"Rječnik": 0.01})

    results = hybrid_search(conn, "rječnik", FakeEngine(), reranker)
    limited = hybrid_search(conn, "rječnik", FakeEngine(), reranker, limit=1)

    assert [result.filename for result in results] == ["o_rjecniku.txt", "rjecnik.txt"]
    assert [result.doc_kind for result in results] == ["text", "wordlist"]
    assert [result.filename for result in limited] == ["o_rjecniku.txt"]


class CountingEngine(FakeEngine):
    def __init__(self):
        self.queries = 0

    def encode_query(self, query):
        self.queries += 1
        return super().encode_query(query)


def test_dense_index_reloads_only_after_database_changes(conn, monkeypatch):
    first = add_document(conn, "a.txt", ["Prvi"], [[1, 0, 0, 0]])
    index = DenseIndex()
    loads = []
    original = conn.execute

    class Tracking:
        def execute(self, sql, *args):
            if "c.embedding" in sql:
                loads.append(sql)
            return original(sql, *args)

    tracking = Tracking()
    engine = CountingEngine()

    assert set(dense_stats(tracking, "x", engine, index)) == {first}
    assert set(dense_stats(tracking, "x", engine, index)) == {first}
    assert len(loads) == 1

    second = add_document(conn, "b.txt", ["Drugi"], [[0, 1, 0, 0]])
    assert set(dense_stats(tracking, "x", engine, index)) == {first, second}
    assert len(loads) == 2

    conn.execute("UPDATE documents SET indexed_at = 'zzz' WHERE id = ?", (first,))
    dense_stats(tracking, "x", engine, index)
    assert len(loads) == 3


class QueryRecordingReranker(FixedReranker):
    def __init__(self, scores):
        super().__init__(scores)
        self.queries = []

    def score(self, query, passages):
        self.queries.append(query)
        return super().score(query, passages)


class QueryRecordingEngine(FakeEngine):
    def __init__(self):
        self.queries = []

    def encode_query(self, query):
        self.queries.append(query)
        return super().encode_query(query)


def test_search_text_keeps_dj_and_adds_d_variants():
    assert search_text("Django i uredjaj, uređaj") == "django i uredjaj, uredaj\ndango uredaj"
    assert search_text("Bez varijanti") == "bez varijanti"


def test_query_spellings_use_corpus_forms_and_canonical_terms(conn):
    add_document(conn, "popis.txt", ["Novi električni uređaj i računarske mreže"])
    add_document(conn, "mreze.md", ["Racunarske mreze povezuju racunare"])
    add_document(conn, "kod.cpp.txt", ["char _uredjaj[30]; uredjaj uredjaj uredjaj"])
    add_document(conn, "django.md", ["Django adjust"])

    for query in ("uredaj", "uređaj", "uredjaj"):
        assert query_spellings(conn, query) == ["uređaj"], query
    for query in ("racunarske mreze", "računarske mreže"):
        assert query_spellings(conn, query) == ["računarske mreže", "racunarske mreze"], query
    assert query_spellings(conn, "Racunarske") == ["Računarske", "Racunarske"]
    assert query_spellings(conn, "django adjust") == ["django adjust"]
    assert query_spellings(conn, "cpp") == query_spellings(conn, "c++") == ["C++"]
    assert query_spellings(conn, "C# i .NET") == ["C# i .NET"]


def test_reranker_takes_best_score_over_spellings(conn):
    add_document(conn, "popis.txt", ["Računarske mreže i uređaj"], [[1, 0, 0, 0]])
    add_document(conn, "mreze.md", ["Racunarske mreze povezuju racunare"], [[0, 1, 0, 0]])

    class SpellingReranker:
        def __init__(self):
            self.queries = []

        def score(self, query, passages):
            self.queries.append(query)
            return np.array(
                [0.9 if query.split()[0] in passage else 0.01 for passage in passages],
                dtype=np.float32,
            )

    reranker = SpellingReranker()
    results = {
        query: sorted(result.filename for result in hybrid_search(conn, query, FakeEngine(), reranker))
        for query in ("racunarske mreze", "računarske mreže")
    }

    assert results["racunarske mreze"] == results["računarske mreže"] == ["mreze.md", "popis.txt"]
    assert set(reranker.queries) == {"računarske mreže", "racunarske mreze"}


def test_dj_spellings_give_same_results(conn):
    add_document(conn, "popis_stvari.txt", ["Novi električni uređaj u kuhinji"], [[1, 0, 0, 0]])
    add_document(conn, "rok2jul.txt", ["char _uredjaj[30]; // Bosch"], [[0, 1, 0, 0]])
    add_document(conn, "django.md", ["Django adjust settings"], [[0, 0, 1, 0]])
    reranker = QueryRecordingReranker({"kuhinji": 0.0734, "Bosch": 0.0337, "Django": 0.001})
    engine = QueryRecordingEngine()

    results = {
        query: [(result.filename, round(result.score, 4)) for result in
                hybrid_search(conn, query, engine, reranker)]
        for query in ("uredaj", "uređaj", "uredjaj")
    }
    quoted = hybrid_search(conn, '"uređaj"', engine, reranker)

    assert results["uredaj"] == results["uređaj"] == results["uredjaj"] == [
        ("popis_stvari.txt", round(0.7 * 0.0734 + 0.3, 4))
    ]
    assert set(reranker.queries[:3]) == {"uređaj"}
    assert set(engine.queries[:3]) == {"uređaj"}
    assert sorted(result.filename for result in quoted) == ["popis_stvari.txt", "rok2jul.txt"]


def test_english_dj_words_match_without_mangling(conn):
    django = add_document(conn, "django.md", ["Django adjust settings"])
    add_document(conn, "dango.txt", ["Dango je slatkiš"])

    stats = keyword_stats(conn, query_terms("django"))

    assert fold("Django adjust adjacent") == "django adjust adjacent"
    assert stats[django].chunk_coverage == 1.0


def test_quoted_phrase_matches_dj_and_dj_free_spellings(conn):
    add_document(conn, "a.txt", ["Ovaj uređaj radi dobro"], [[1, 0, 0, 0]])
    add_document(conn, "b.txt", ["Taj uredjaj radi loše"], [[1, 0, 0, 0]])
    add_document(conn, "c.txt", ["Uređaj ne radi"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"Ovaj": 0.5, "Taj": 0.5, "ne radi": 0.5})

    results = hybrid_search(conn, '"uredjaj radi"', FakeEngine(), reranker)

    assert sorted(result.filename for result in results) == ["a.txt", "b.txt"]


def test_quoted_phrase_matches_folder_names(conn):
    add_document(conn, "baze_podataka/biljeske.txt", ["SQL indeksi"], [[1, 0, 0, 0]])
    add_document(conn, "ostalo/baze.txt", ["Nešto drugo"], [[1, 0, 0, 0]])
    reranker = FixedReranker({"SQL": 0.01, "Nešto": 0.01})

    results = hybrid_search(conn, '"baze podataka"', FakeEngine(), reranker)

    assert [result.filename for result in results] == ["biljeske.txt"]


def test_word_lists_stay_below_content_without_reranker(conn):
    add_document(conn, "rjecnik.txt", [], doc_kind="wordlist")
    add_document(conn, "o_rjecniku.txt", ["Rječnik bosanskog jezika"], [[1, 0, 0, 0]])

    results = hybrid_search(conn, "rječnik", FakeEngine(), None)

    assert [result.filename for result in results] == ["o_rjecniku.txt", "rjecnik.txt"]
    assert results[1].score <= results[0].score


def _economics_chunks(total=20, mentions=(5, 12), word="anatomija"):
    return [
        f"Poglavlje {index}: marža, PDV i obračun troškova."
        + (f" Ovo je {word} jednog tržišta." if index in mentions else "")
        for index in range(total)
    ]


def test_keyword_stats_measure_term_concentration(conn):
    big = add_document(conn, "ekonomija.pdf", _economics_chunks())
    small = add_document(conn, "popis_stvari.txt", ["Novi električni uređaj, anatomija"])

    stats = keyword_stats(conn, query_terms("anatomija"))

    assert (stats[big].hit_chunks, stats[big].total_chunks) == (2, 20)
    assert stats[big].concentration == pytest.approx(0.1)
    assert (stats[small].hit_chunks, stats[small].total_chunks) == (1, 1)


def test_incidental_mention_in_large_document_needs_quotes(conn):
    add_document(conn, "ekonomija.pdf", _economics_chunks())
    reranker = FixedReranker({"ekonomija.pdf": 0.125})

    plain = hybrid_search(conn, "anatomija", None, reranker)
    quoted = hybrid_search(conn, '"anatomija"', None, reranker)

    assert plain == []
    assert [result.filename for result in quoted] == ["ekonomija.pdf"]
    assert quoted[0].score == pytest.approx(0.7 * 0.125 + 0.3 * (0.1 / 0.15))


def test_small_document_with_low_reranker_score_still_passes(conn):
    add_document(conn, "ekonomija.pdf", _economics_chunks(word="uređaj"))
    add_document(conn, "popis_stvari.txt", ["Novi električni uređaj u kuhinji"])
    reranker = FixedReranker({"ekonomija.pdf": 0.125, "popis_stvari": 0.073})

    for query in ("uredaj", "uređaj", "uredjaj"):
        results = hybrid_search(conn, query, None, reranker)
        assert [(r.filename, round(r.score, 4)) for r in results] == [
            ("popis_stvari.txt", round(0.7 * 0.073 + 0.3, 4))
        ], query


def test_rare_word_in_large_document_passes_with_high_reranker_score(conn):
    add_document(conn, "skripta.pdf", _economics_chunks(word="ekonomija"))
    reranker = FixedReranker({"skripta.pdf": 0.45})

    results = hybrid_search(conn, "ekonomija", None, reranker)

    assert [result.filename for result in results] == ["skripta.pdf"]
    assert results[0].score == pytest.approx(0.7 * 0.45 + 0.3 * (0.1 / 0.15))


def test_large_document_passes_when_term_is_in_name_or_concentrated(conn):
    add_document(conn, "anatomija_skripta.pdf", _economics_chunks())
    add_document(conn, "atlas.pdf", _economics_chunks(mentions=range(0, 20, 4)))
    reranker = FixedReranker({"anatomija_skripta": 0.01, "atlas": 0.1})

    results = hybrid_search(conn, "anatomija", None, reranker)

    assert sorted(result.filename for result in results) == ["anatomija_skripta.pdf", "atlas.pdf"]


def test_large_document_without_the_word_still_passes_semantically(conn):
    add_document(conn, "ispit.pdf", _economics_chunks(mentions=()), [[1, 0, 0, 0]] * 20)
    reranker = FixedReranker({"ispit.pdf": 0.067})

    results = hybrid_search(conn, "ekonomika", FakeEngine(), reranker)

    assert [result.filename for result in results] == ["ispit.pdf"]
    assert results[0].score == pytest.approx(0.7 * 0.067)


def test_incidental_phrase_in_large_document_skips_same_chunk_exception(conn):
    add_document(conn, "ekonomija.pdf", _economics_chunks(mentions=(7,), word="plavi slon"))
    add_document(conn, "zid_teksta.txt", ["planina plavi slon rijeka"])
    reranker = FixedReranker({"ekonomija.pdf": 0.01, "zid_teksta": 0.01})

    results = hybrid_search(conn, "plavi slon", None, reranker)

    assert [result.filename for result in results] == ["zid_teksta.txt"]


class StubJudge:
    def __init__(self, accept, *, paused=False):
        self.accept = accept
        self.calls = []
        self.paused = paused
        self.resumed = 0

    def resume(self):
        self.resumed += 1

    def relevant(self, topic, documents):
        self.calls.append((topic, documents))
        return {
            document_id
            for document_id, text in documents
            if any(word in text for word in self.accept)
        }


def _path(conn, document_id):
    return conn.execute("SELECT source_path FROM documents WHERE id = ?", (document_id,)).fetchone()[0]


def test_hybrid_search_never_asks_the_judge(conn):
    add_document(conn, "mreze.txt", ["Računarske mreže"], [[1, 0, 0, 0]])
    add_document(conn, "porez.txt", ["kamatna stopa"], [[0.9, 0.1, 0, 0]])

    results = hybrid_search(conn, "mreže", FakeEngine(), KeywordReranker("mreže"))

    assert [r.filename for r in results] == ["mreze.txt"]


def test_second_opinion_judges_documents_missing_from_results(conn):
    mreze = add_document(conn, "mreze.txt", ["Računarske mreže i TCP"], [[1, 0, 0, 0]])
    add_document(conn, "porez.txt", ["PDV i kamatna stopa"], [[0.9, 0.1, 0, 0]])
    add_document(conn, "kamata.txt", ["kamatna stopa banke"], [[0.8, 0.2, 0, 0]])
    add_document(conn, "kolac.txt", ["recept za kolač"], [[0.7, 0.3, 0, 0]])
    judge = StubJudge(["kamatna"])

    found, complete = second_opinion(
        conn, "mreže", FakeEngine(), judge, exclude={_path(conn, mreze)}, score=0.9
    )

    assert complete
    assert judge.resumed == 1
    assert [item.filename for item in found] == ["porez.txt", "kamata.txt"]
    assert [item.score for item in found] == pytest.approx([0.7 * DEFAULT_THRESHOLD] * 2)
    assert found[0].preview == "PDV i kamatna stopa"
    topic, judged = judge.calls[0]
    assert topic == "mreže"
    assert mreze not in {document_id for document_id, _ in judged}
    assert judged[0][1] == "porez.txt\nPDV i kamatna stopa"


def test_second_opinion_keeps_lower_score_than_results(conn):
    add_document(conn, "porez.txt", ["kamatna stopa"], [[0.9, 0.1, 0, 0]])

    found, _ = second_opinion(
        conn, "mreže", FakeEngine(), StubJudge(["kamatna"]), exclude=set(), score=0.01
    )

    assert found[0].score == 0.01


def test_second_opinion_only_judges_nearest_text_documents(conn, monkeypatch):
    monkeypatch.setattr("dirseek.ai.hybrid.SECOND_OPINION_CANDIDATES", 2)
    near = add_document(conn, "a.txt", ["prvi"], [[1, 0, 0, 0]])
    add_document(conn, "rjecnik.txt", ["abeceda"], [[0.95, 0.05, 0, 0]], doc_kind="wordlist")
    add_document(conn, "c.txt", ["treci"], [[0.5, 0.5, 0, 0]])
    judge = StubJudge(["prvi", "treci", "abeceda"])

    found, _ = second_opinion(conn, "nešto", FakeEngine(), judge, exclude=set(), score=1.0)

    assert [document_id for document_id, _ in judge.calls[0][1]] == [near]
    assert [item.filename for item in found] == ["a.txt"]


def test_second_opinion_skips_exact_phrases_and_empty_candidates(conn):
    only = add_document(conn, "mreze.txt", ["Računarske mreže"], [[1, 0, 0, 0]])
    judge = StubJudge(["mreže"])

    phrase = second_opinion(conn, '"mreže"', FakeEngine(), judge, exclude=set(), score=1.0)
    empty = second_opinion(
        conn, "mreže", FakeEngine(), judge, exclude={_path(conn, only)}, score=1.0
    )

    assert phrase == ([], True)
    assert empty == ([], True)
    assert judge.calls == []
    assert second_opinion_topic('"mreže"') is None
    assert second_opinion_topic(" Računarske   mreže ") == "Računarske mreže"


def test_second_opinion_reports_incomplete_answer(conn):
    add_document(conn, "porez.txt", ["kamatna stopa"], [[0.9, 0.1, 0, 0]])

    found, complete = second_opinion(
        conn, "porez", FakeEngine(), StubJudge([], paused=True), exclude=set(), score=1.0
    )

    assert (found, complete) == ([], False)


def test_second_opinion_sees_best_chunk_of_long_documents(conn):
    add_document(
        conn,
        "dug.txt",
        ["uvod " * 600, "kamatna stopa i porezi"],
        [[0, 1, 0, 0], [0.9, 0.1, 0, 0]],
    )
    judge = StubJudge(["kamatna"])

    found, _ = second_opinion(conn, "mreže", FakeEngine(), judge, exclude=set(), score=1.0)

    passage = judge.calls[0][1][0][1]
    assert passage.startswith("dug.txt\nkamatna stopa i porezi\nuvod")
    assert len(passage) < 900
    assert found[0].preview == "kamatna stopa i porezi"


def test_second_opinion_searches_candidates_as_a_topic(conn):
    class RecordingEngine(FakeEngine):
        def __init__(self):
            self.queries = []

        def encode_query(self, query):
            self.queries.append(query)
            return super().encode_query(query)

    add_document(conn, "porez.txt", ["kamatna stopa"], [[0.9, 0.1, 0, 0]])
    engine = RecordingEngine()

    second_opinion(conn, "Ekonomija", engine, StubJudge([]), exclude=set(), score=1.0)

    assert engine.queries == ["Dokument na temu: Ekonomija"]
