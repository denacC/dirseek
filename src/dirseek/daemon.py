import json
import os
import socket
import socketserver
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from dirseek.settings import Settings

if TYPE_CHECKING:
    from dirseek.ai.embeddings import EmbeddingEngine
    from dirseek.ai.hybrid import DenseIndex
    from dirseek.ai.judge import OllamaJudge
    from dirseek.ai.reranker import Reranker

CLIENT_TIMEOUT = 120.0
MAX_REQUEST_BYTES = 64 * 1024


def socket_path(settings: Settings) -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(runtime) / "dirseek" if runtime else settings.cache_dir
    return base / "search.sock"


def run_search(
    settings: Settings,
    engine: "EmbeddingEngine | None",
    reranker: "Reranker | None",
    request: dict,
    dense_index: "DenseIndex | None" = None,
) -> list[dict]:
    from dirseek.ai.hybrid import hybrid_search
    from dirseek.db import connect

    threshold = request.get("threshold")

    with closing(connect(settings.db_path)) as conn:
        results = hybrid_search(
            conn,
            str(request["query"]),
            engine,
            reranker if request.get("rerank", True) else None,
            limit=int(request.get("limit", 10)),
            threshold=settings.rerank_threshold if threshold is None else float(threshold),
            dense_index=dense_index,
        )

    return result_dicts(results)


def result_dicts(results) -> list[dict]:
    return [
        {
            "filename": result.filename,
            "source_path": str(result.source_path),
            "score": result.score,
            "doc_kind": result.doc_kind,
        }
        for result in results
    ]


def run_second_opinion(
    settings: Settings,
    engine: "EmbeddingEngine | None",
    judge: "OllamaJudge | None",
    request: dict,
    dense_index: "DenseIndex | None" = None,
) -> dict:
    from dirseek.ai.hybrid import second_opinion
    from dirseek.db import connect

    if engine is None or judge is None:
        return {"results": [], "complete": False}

    with closing(connect(settings.db_path)) as conn:
        results, complete = second_opinion(
            conn,
            str(request["query"]),
            engine,
            judge,
            exclude={str(path) for path in request.get("exclude", [])},
            score=float(request["score"]),
            dense_index=dense_index,
        )

    return {"results": [asdict(result) for result in results], "complete": complete}


def serve(
    settings: Settings,
    engine: "EmbeddingEngine | None",
    reranker: "Reranker | None",
    on_ready=None,
    on_server=None,
    judge: "OllamaJudge | None" = None,
) -> None:
    from dirseek.ai.hybrid import DenseIndex
    from dirseek.db import connect

    path = socket_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    dense_index = DenseIndex()
    if engine is not None and settings.db_path.exists():
        with closing(connect(settings.db_path)) as conn:
            dense_index.load(conn, engine.model_name)

    if path.exists():
        if query_daemon(settings, None) is not None:
            raise RuntimeError(f"dirseek service is already running: {path}")
        path.unlink()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            line = self.rfile.readline(MAX_REQUEST_BYTES)
            try:
                request = json.loads(line)
                if request.get("ping"):
                    response = {"ok": True}
                elif request.get("second_opinion"):
                    response = run_second_opinion(settings, engine, judge, request, dense_index)
                else:
                    response = {
                        "results": run_search(settings, engine, reranker, request, dense_index)
                    }
            except Exception as error:
                response = {"error": f"{type(error).__name__}: {error}"}
            self.wfile.write(json.dumps(response).encode() + b"\n")

    old_umask = os.umask(0o177)
    try:
        server = socketserver.UnixStreamServer(str(path), Handler)
    finally:
        os.umask(old_umask)

    try:
        if on_server is not None:
            on_server(server)
        if on_ready is not None:
            on_ready(path)
        server.serve_forever()
    finally:
        server.server_close()
        path.unlink(missing_ok=True)


def call_daemon(settings: Settings, payload: dict) -> dict | None:
    path = socket_path(settings)
    if not path.exists():
        return None

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(CLIENT_TIMEOUT)
            client.connect(str(path))
            client.sendall(json.dumps(payload).encode() + b"\n")
            with client.makefile("rb") as stream:
                response = json.loads(stream.readline())
    except (OSError, ValueError):
        return None

    if "error" in response:
        raise RuntimeError(response["error"])

    return response


def query_daemon(settings: Settings, request: dict | None) -> list[dict] | None:
    response = call_daemon(settings, request if request is not None else {"ping": True})
    if response is None:
        return None
    return response.get("results", [])
