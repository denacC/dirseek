import sqlite3
import sys
from typing import Annotated

import typer
from rich.text import Text

from dirseek.cli import common, models, session
from dirseek.cli.app import app
from dirseek.settings import Settings
from dirseek.theme import file_size, format_size, get_console, line, panel, size_text


def run_search(
    settings: Settings,
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    threshold: float | None,
) -> list[dict] | None:
    total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    if total_chunks == 0:
        typer.echo("The index is empty. Run /index first.")
        return None

    from dirseek.daemon import query_daemon

    try:
        remote = query_daemon(
            settings,
            {"query": query, "limit": limit, "threshold": threshold},
        )
    except RuntimeError as error:
        common.fail(f"dirseek service: {error}")

    if remote is not None:
        return remote

    embedded = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL AND model_name = ?",
        (settings.embedding_model,),
    ).fetchone()[0]
    engine = session.current.engine
    if embedded and engine is None:
        typer.echo("Loading AI models...")
        engine = session.current.engine = models.load_embedding_engine(settings)
    elif not embedded:
        engine = None
        common.warn(
            "no embeddings for model "
            f"{settings.embedding_model}; only keyword search is used. "
            "Run /index."
        )

    reranker = models.load_reranker(settings)

    from dirseek.ai.hybrid import hybrid_search
    from dirseek.daemon import result_dicts

    try:
        results = hybrid_search(
            conn,
            query,
            engine,
            reranker,
            limit=limit,
            threshold=settings.rerank_threshold if threshold is None else threshold,
        )
    except ValueError as error:
        common.fail(str(error))

    return result_dicts(results)


@app.command(help="Search documents by keywords and meaning.")
def search(
    query: Annotated[
        str,
        typer.Argument(help="Query text."),
    ],
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            min=1,
            help="Maximum number of results.",
        ),
    ] = 10,
    threshold: Annotated[
        float | None,
        typer.Option(
            "--threshold",
            min=0.0,
            max=1.0,
            help="Minimum relevance score (0 to 1).",
        ),
    ] = None,
) -> None:
    if not query.strip():
        common.fail("The query cannot be empty.")

    settings = common.load_settings()

    with common.database(settings) as conn:
        results = run_search(settings, conn, query, limit, threshold)
        if results is None:
            return

        session.current.remember(query, limit, threshold, results)
        print_results(query, results)
        offer_second_opinion(settings, conn, query, limit, results)


def result_rows(results: list[dict], start: int = 1) -> list[Text]:
    rows: list[Text] = []
    for index, result in enumerate(results, start=start):
        if result.get("second_opinion"):
            label = " (Qwen)"
        elif result["doc_kind"] == "wordlist":
            label = " (word list, name match)"
        else:
            label = ""
        rows += [
            Text(),
            Text.assemble(
                (f"{index}. ", "sd.muted"),
                (result["filename"], "sd.title"),
                (label, "sd.mist"),
                size_text(file_size(result["source_path"])),
            ),
            Text.assemble(("   Score: ", "sd.muted"), (f"{result['score']:.4f}", "sd.value")),
            Text.assemble(("   Path: ", "sd.muted"), (result["source_path"], "sd.muted")),
        ]
    return rows


def print_results(query: str, results: list[dict]) -> None:
    if not results:
        line(("No relevant documents for this query.", "sd.muted"))
        return

    rows = [
        Text.assemble(("Query: ", "sd.label"), (query, "sd.value")),
        Text.assemble(("Documents found: ", "sd.label"), (str(len(results)), "sd.value")),
        *result_rows(results),
    ]
    panel("Results", rows)


def can_offer_second_opinion(
    settings: Settings, conn: sqlite3.Connection, query: str, limit: int, results: list[dict]
):
    from dirseek.ai.hybrid import second_opinion_topic

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    if len(results) >= limit or second_opinion_topic(query) is None:
        return None
    embedded = conn.execute(
        "SELECT 1 FROM chunks WHERE embedding IS NOT NULL AND model_name = ? LIMIT 1",
        (settings.embedding_model,),
    ).fetchone()
    if embedded is None:
        return None
    judge = models.load_judge(settings)
    if judge is None or not judge.available():
        return None
    return judge


def second_opinion_request(
    settings: Settings, conn: sqlite3.Connection, judge, request: dict
) -> dict:
    from dirseek.daemon import call_daemon

    response = call_daemon(settings, request)
    if response is not None:
        return response

    from dataclasses import asdict

    from dirseek.ai.hybrid import second_opinion
    if session.current.engine is None:
        session.current.engine = models.load_embedding_engine(settings)
    found, complete = second_opinion(
        conn,
        request["query"],
        session.current.engine,
        judge,
        exclude=set(request["exclude"]),
        score=request["score"],
    )
    return {"results": [asdict(item) for item in found], "complete": complete}


def size_label(path: str) -> str:
    size = file_size(path)
    return format_size(size) if size is not None else ""


def offer_second_opinion(
    settings: Settings, conn: sqlite3.Connection, query: str, limit: int, results: list[dict]
) -> None:
    judge = can_offer_second_opinion(settings, conn, query, limit, results)
    if judge is None:
        return

    if not typer.confirm(
        "Do you want Qwen to review the remaining documents and look for more relevant ones?",
        default=False,
    ):
        return

    from dirseek.ai.hybrid import DEFAULT_THRESHOLD, RERANK_WEIGHT

    request = {
        "second_opinion": True,
        "query": query,
        "exclude": [result["source_path"] for result in results],
        "score": min(
            (result["score"] for result in results), default=RERANK_WEIGHT * DEFAULT_THRESHOLD
        ),
    }
    session.current.judge = judge
    try:
        with get_console().status("Qwen is looking for documents… (Ctrl+C to stop)"):
            response = second_opinion_request(settings, conn, judge, request)
    except KeyboardInterrupt:
        line(("The Qwen check was stopped.", "sd.muted"))
        return
    except RuntimeError as error:
        common.warn(f"The Qwen check failed: {error}")
        return
    finally:
        session.current.unload_judge()

    found = response.get("results", [])
    complete = response.get("complete", False)
    if not found:
        if complete:
            line(("Qwen found no additional documents.", "sd.muted"))
        else:
            line(("The Qwen check failed (Ollama did not answer in time).", "sd.warning"))
        return
    if not complete:
        line(("Qwen did not get through all documents; showing what it found.", "sd.muted"))

    from dirseek.shell import select_files

    chosen = select_files(
        f"Qwen suggests {common.files_text(len(found))}",
        [
            (item["filename"], size_label(item["source_path"]), item["source_path"], item["preview"])
            for item in found
        ],
    )
    if not chosen:
        line(("Qwen suggestions were not added.", "sd.muted"))
        return

    added = [
        {
            "filename": found[index]["filename"],
            "source_path": found[index]["source_path"],
            "score": found[index]["score"],
            "doc_kind": "text",
            "second_opinion": True,
        }
        for index in chosen
    ]
    start = len(results) + 1
    results.extend(added)
    panel(
        "Added from the Qwen check",
        [
            Text.assemble(("Total documents: ", "sd.label"), (str(len(results)), "sd.value")),
            *result_rows(added, start),
        ],
    )
