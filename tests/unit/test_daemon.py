import threading

import numpy as np

from dirseek.daemon import query_daemon, serve, socket_path
from dirseek.db import init_db
from dirseek.indexer.chunk_store import replace_document_chunks
from dirseek.indexer.chunker import TextChunk
from dirseek.settings import Settings


class FakeEngine:
    model_name = "fake"

    def encode_query(self, query):
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeReranker:
    def score(self, query, passages):
        hit = "mre" in query
        return np.array([0.9 if hit and "mreže" in p else 0.0 for p in passages], dtype=np.float32)


def test_daemon_answers_search_requests(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    settings = Settings(tmp_path / "c", tmp_path / "d", tmp_path / "k")
    conn = init_db(settings.db_path)
    conn.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
    document_id = conn.execute(
        "INSERT INTO documents (source_id, source_path, filename, extension, size_bytes,"
        " mtime_ns, status, indexed_at) VALUES (1, '/x/mreze.txt', 'mreze.txt', '.txt',"
        " 1, 1, 'indexed', 'now')"
    ).lastrowid
    replace_document_chunks(
        conn,
        document_id,
        [TextChunk(0, "Računarske mreže", 2)],
        np.array([[1.0, 0.0]], dtype=np.float32),
        "fake",
    )
    conn.close()

    assert query_daemon(settings, {"query": "mreže"}) is None

    ready = threading.Event()
    threading.Thread(
        target=serve,
        args=(settings, FakeEngine(), FakeReranker()),
        kwargs={"on_ready": lambda _path: ready.set()},
        daemon=True,
    ).start()
    assert ready.wait(5)

    assert socket_path(settings).stat().st_mode & 0o077 == 0
    results = query_daemon(settings, {"query": "računarske mreže", "limit": 5})
    assert [item["filename"] for item in results] == ["mreze.txt"]
    assert query_daemon(settings, {"query": "recepti za kolače"}) == []


def test_daemon_warms_dense_index_before_ready(tmp_path, monkeypatch):
    from dirseek.ai.hybrid import DenseIndex

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    settings = Settings(tmp_path / "c", tmp_path / "d", tmp_path / "k")
    conn = init_db(settings.db_path)
    conn.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
    document_id = conn.execute(
        "INSERT INTO documents (source_id, source_path, filename, extension, size_bytes,"
        " mtime_ns, status, indexed_at) VALUES (1, '/x/a.txt', 'a.txt', '.txt',"
        " 1, 1, 'indexed', 'now')"
    ).lastrowid
    replace_document_chunks(
        conn, document_id, [TextChunk(0, "Tekst", 1)], np.array([[1.0, 0.0]]), "fake"
    )
    conn.close()

    loads = []
    original = DenseIndex.load

    def tracking_load(self, connection, model_name):
        loads.append(model_name)
        return original(self, connection, model_name)

    monkeypatch.setattr(DenseIndex, "load", tracking_load)
    servers = []
    ready = threading.Event()
    threading.Thread(
        target=serve,
        args=(settings, FakeEngine(), FakeReranker()),
        kwargs={"on_ready": lambda _path: ready.set(), "on_server": servers.append},
        daemon=True,
    ).start()
    assert ready.wait(5)

    assert loads == ["fake"]
    servers[0].shutdown()


class RecordingJudge:
    paused = False

    def __init__(self):
        self.topics = []

    def resume(self):
        pass

    def relevant(self, topic, documents):
        self.topics.append(topic)
        return {document_id for document_id, _ in documents}


def test_search_and_second_opinion_are_separate_requests(tmp_path):
    from dirseek.daemon import run_search, run_second_opinion

    settings = Settings(tmp_path / "c", tmp_path / "d", tmp_path / "k")
    conn = init_db(settings.db_path)
    conn.execute("INSERT INTO sources VALUES (1, '/x', 'now')")
    for name, text, vector in (("mreze.txt", "Računarske mreže", [1.0, 0.0]),
                               ("porez.txt", "PDV i porezi", [0.9, 0.1])):
        document_id = conn.execute(
            "INSERT INTO documents (source_id, source_path, filename, extension, size_bytes,"
            " mtime_ns, status, indexed_at) VALUES (1, ?, ?, '.txt', 1, 1, 'indexed', 'now')",
            (f"/x/{name}", name),
        ).lastrowid
        replace_document_chunks(
            conn, document_id, [TextChunk(0, text, 2)], np.array([vector]), "fake"
        )
    conn.commit()
    conn.close()
    judge = RecordingJudge()

    searched = run_search(settings, FakeEngine(), FakeReranker(), {"query": "mreže"})
    request = {"query": "mreže", "exclude": ["/x/mreze.txt"], "score": 0.5}
    second = run_second_opinion(settings, FakeEngine(), judge, request)
    missing = run_second_opinion(settings, FakeEngine(), None, request)

    assert [item["filename"] for item in searched] == ["mreze.txt"]
    assert judge.topics == ["mreže"]
    assert second["complete"] is True
    assert [item["filename"] for item in second["results"]] == ["porez.txt"]
    assert set(second["results"][0]) == {"filename", "source_path", "score", "preview"}
    assert missing == {"results": [], "complete": False}
