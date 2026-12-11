import os

import typer

from dirseek.cli import common
from dirseek.settings import Settings


def load_embedding_engine(settings: Settings, on_download=None):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    from dirseek.ai.embeddings import EmbeddingEngine

    try:
        return EmbeddingEngine.load(
            settings.embedding_model,
            device=settings.device,
            offline=True,
        )
    except Exception:
        if on_download:
            on_download()
        typer.echo(f"Model is not available locally, downloading: {settings.embedding_model}")

    try:
        return EmbeddingEngine.load(
            settings.embedding_model,
            device=settings.device,
            offline=False,
        )

    except Exception as error:
        common.fail(
            "Could not load the local AI model.\n"
            f"Details: {type(error).__name__}: {error}\n"
            "Check the model installation."
        )


def load_reranker(settings: Settings, on_download=None):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    from dirseek.ai.reranker import Reranker

    for offline in (True, False):
        try:
            return Reranker.load(
                settings.reranker_model,
                device=settings.device,
                offline=offline,
            )
        except Exception as error:
            if offline:
                if on_download:
                    on_download()
                typer.echo(f"Reranker is not available locally, downloading: {settings.reranker_model}")
                continue
            common.warn(
                f"reranker not loaded ({type(error).__name__}: {error}); "
                "results are not filtered by the relevance threshold."
            )
    return None


def load_judge(settings: Settings):
    if not settings.second_opinion:
        return None

    from dirseek.ai.judge import OllamaJudge

    return OllamaJudge(settings.ollama_model, settings.ollama_url)
