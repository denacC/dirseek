import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from dirseek.ai.judge import (
    ANSWER_SCHEMA,
    RETRY_AFTER,
    OllamaJudge,
    build_messages,
    parse_selection,
)
from dirseek.cli import models
from dirseek.settings import Settings


class FakeOllama:
    def __init__(self):
        self.models = [{"name": "qwen3.5:4b", "model": "qwen3.5:4b"}]
        self.chats: list[dict] = []
        self.tag_calls = 0
        self.answer = lambda payload: {"message": {"content": '{"relevant": [1]}'}}
        self.status = 200
        self.delay = 0.0
        self.slow_from = 0
        self.raw = None

    def handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, body: bytes) -> None:
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                fake.tag_calls += 1
                self._send(json.dumps({"models": fake.models}).encode())

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.chats.append(payload)
                if len(fake.chats) > fake.slow_from:
                    time.sleep(fake.delay)
                body = fake.raw if fake.raw is not None else json.dumps(fake.answer(payload))
                try:
                    self._send(body.encode())
                except OSError:
                    pass

        return Handler


@pytest.fixture
def ollama():
    fake = FakeOllama()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield fake
    server.shutdown()
    server.server_close()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def documents(count):
    return [(100 + index, f"dokument {index}") for index in range(count)]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"relevant": [1, 3]}', {0, 2}),
        ('{"relevant": []}', set()),
        ('{"relevant": [0, 4, -1, 2]}', {1}),
        ('{"relevant": [true, "2", 2.0, 1]}', {0}),
        ('{"relevant": "1"}', set()),
        ('{"other": [1]}', set()),
        ("[1, 2]", set()),
        ("da, dokument 1", set()),
        ("", set()),
        (None, set()),
    ],
)
def test_parse_selection_accepts_only_valid_numbers(content, expected):
    assert parse_selection(content, 3) == expected


def test_messages_number_documents_and_trim_long_passages():
    messages = build_messages("Ekonomija", ["prvi\n\ntekst", "x" * 5000])

    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    assert "Topic: Ekonomija" in messages[-1]["content"]
    assert "[1] prvi tekst" in messages[-1]["content"]
    assert len(messages[-1]["content"]) < 1100
    answers = [m["content"] for m in messages if m["role"] == "assistant"]
    assert all("relevant" in json.loads(answer) for answer in answers)


def test_judge_sends_documents_in_batches(ollama):
    ollama.answer = lambda payload: {"message": {"content": '{"relevant": [2]}'}}
    judge = OllamaJudge(url=ollama.url, batch_size=8)

    accepted = judge.relevant("Ekonomija", documents(20))

    assert accepted == {101, 109, 117}
    assert len(ollama.chats) == 3
    payload = ollama.chats[0]
    assert payload["model"] == "qwen3.5:4b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["format"] == ANSWER_SCHEMA
    assert payload["keep_alive"] == "1m"
    assert payload["options"]["temperature"] == 0
    assert payload["options"]["num_ctx"] == 4096
    sizes = [chat["messages"][-1]["content"].count("\n[") for chat in ollama.chats]
    assert sizes == [8, 8, 4]


def test_judge_skips_empty_input_without_network(ollama):
    judge = OllamaJudge(url=ollama.url)

    assert judge.relevant("Ekonomija", []) == set()
    assert judge.relevant("  ", documents(2)) == set()
    assert ollama.tag_calls == 0


def test_judge_falls_back_quietly_when_ollama_is_not_running():
    now = [0.0]
    judge = OllamaJudge(url=f"http://127.0.0.1:{free_port()}", clock=lambda: now[0])

    started = time.monotonic()
    assert judge.relevant("Ekonomija", documents(3)) == set()
    assert time.monotonic() - started < 2
    assert not judge.available()


def test_judge_pauses_when_model_is_missing(ollama):
    ollama.models = [{"name": "gemma3:4b", "model": "gemma3:4b"}]
    now = [0.0]
    judge = OllamaJudge(url=ollama.url, clock=lambda: now[0])

    assert judge.relevant("Ekonomija", documents(3)) == set()
    assert judge.relevant("Ekonomija", documents(3)) == set()
    assert ollama.tag_calls == 1
    assert ollama.chats == []

    ollama.models = [{"name": "qwen3.5:4b", "model": "qwen3.5:4b"}]
    now[0] = RETRY_AFTER + 1
    assert judge.relevant("Ekonomija", documents(3)) == {100}


def test_judge_accepts_latest_tag(ollama):
    ollama.models = [{"name": "moj:latest", "model": "moj:latest"}]

    assert OllamaJudge("moj", ollama.url).available()


def test_judge_pauses_after_server_error(ollama):
    judge = OllamaJudge(url=ollama.url)
    judge.available()
    ollama.status = 500

    assert judge.relevant("Ekonomija", documents(3)) == set()
    assert not judge.available()


def test_judge_ignores_unexpected_model_output(ollama):
    ollama.answer = lambda payload: {"message": {"content": "Da, svi su relevantni."}}

    assert OllamaJudge(url=ollama.url).relevant("Ekonomija", documents(3)) == set()


@pytest.mark.parametrize("raw", ["nije json", "[1, 2]", '{"message": "x"}'])
def test_judge_survives_malformed_responses(ollama, raw):
    judge = OllamaJudge(url=ollama.url)
    assert judge.available()
    ollama.raw = raw

    assert judge.relevant("Ekonomija", documents(3)) == set()


def test_judge_stops_at_deadline_and_keeps_earlier_batches(ollama):
    judge = OllamaJudge(url=ollama.url, batch_size=2, deadline=0.6)
    assert judge.available()
    ollama.slow_from = 1
    ollama.delay = 2.0

    started = time.monotonic()
    accepted = judge.relevant("Ekonomija", documents(6))

    assert time.monotonic() - started < 1.5
    assert accepted == {100}
    assert len(ollama.chats) == 2
    assert judge.relevant("Ekonomija", documents(2)) == set()
    assert len(ollama.chats) == 2
    assert not judge.available()


@pytest.mark.ollama
def test_load_judge_follows_settings(tmp_path):
    enabled = Settings(
        tmp_path, tmp_path, tmp_path, second_opinion=True, ollama_model="moj", ollama_url="http://h:1/"
    )
    disabled = Settings(tmp_path, tmp_path, tmp_path, second_opinion=False)

    judge = models.load_judge(enabled)

    assert isinstance(judge, OllamaJudge)
    assert (judge.model, judge.url) == ("moj", "http://h:1")
    assert models.load_judge(disabled) is None


def test_unload_frees_the_model_and_ignores_missing_ollama(ollama):
    OllamaJudge(url=ollama.url).unload()
    OllamaJudge(url=f"http://127.0.0.1:{free_port()}").unload()

    assert ollama.chats == [{"model": "qwen3.5:4b", "keep_alive": 0}]
