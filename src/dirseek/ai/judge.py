import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from contextlib import suppress

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3.5:4b"
BATCH_SIZE = 8
KEEP_ALIVE = "1m"
UNLOAD_TIMEOUT = 5.0
CHECK_TIMEOUT = 1.0
DEADLINE = 30.0
RETRY_AFTER = 60.0
CONTEXT_TOKENS = 4096
ERRORS = (OSError, ValueError, TypeError, http.client.HTTPException)
MAX_ANSWER_TOKENS = 64
PASSAGE_CHARS = 900

SYSTEM = (
    "You are a strict document classifier for a personal file search. The user gives a search "
    "topic and numbered documents (usually in Bosnian/Croatian/Serbian). A document is relevant "
    "only if its main subject clearly belongs to that topic or field, even when the topic word "
    "itself never appears. A document is not relevant if it is about something else, even if it "
    "shares a word, belongs to a neighbouring field or is loosely connected. When unsure, "
    "leave the document out. Reply with JSON only: "
    '{"relevant": [numbers of relevant documents]}. Use an empty list when none are relevant.'
)

SHOTS = (
    (
        "Medicina",
        (
            "Antibiotici se propisuju kod bakterijskih infekcija, doza zavisi od težine pacijenta.",
            "Ugovor o zakupu stana potpisuju zakupodavac i zakupac na period od godinu dana.",
            "Simptomi gripe su temperatura, kašalj i bolovi u mišićima.",
        ),
        [1, 3],
    ),
    (
        "Hemija",
        (
            "Integral funkcije računa se kao granična vrijednost Riemannove sume.",
            "SQL upit koristi JOIN za spajanje dvije tabele po ključu.",
            "Recept za palačinke: jaja, mlijeko, brašno i prstohvat soli.",
        ),
        [],
    ),
    (
        "Pravo",
        (
            "Košarkaška reprezentacija je osvojila turnir nakon produžetka u finalu.",
            "Zakon o obligacionim odnosima uređuje ugovore i naknadu štete.",
        ),
        [2],
    ),
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"relevant": {"type": "array", "items": {"type": "integer"}}},
    "required": ["relevant"],
}


def _documents_text(topic: str, passages: Sequence[str]) -> str:
    numbered = "\n\n".join(
        f"[{number}] {' '.join(passage.split())[:PASSAGE_CHARS]}"
        for number, passage in enumerate(passages, start=1)
    )
    return f"Topic: {topic}\n\nDocuments:\n{numbered}"


def build_messages(topic: str, passages: Sequence[str]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM}]
    for shot_topic, shot_passages, answer in SHOTS:
        messages.append({"role": "user", "content": _documents_text(shot_topic, shot_passages)})
        messages.append({"role": "assistant", "content": json.dumps({"relevant": answer})})
    messages.append({"role": "user", "content": _documents_text(topic, passages)})
    return messages


def parse_selection(content: object, count: int) -> set[int]:
    if not isinstance(content, str):
        return set()
    try:
        answer = json.loads(content)
    except ValueError:
        return set()
    numbers = answer.get("relevant") if isinstance(answer, dict) else None
    if not isinstance(numbers, list):
        return set()
    return {
        number - 1
        for number in numbers
        if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= count
    }


class OllamaJudge:
    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        url: str = OLLAMA_URL,
        *,
        batch_size: int = BATCH_SIZE,
        deadline: float = DEADLINE,
        keep_alive: str | int = KEEP_ALIVE,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model
        self.url = url.rstrip("/")
        self.batch_size = max(1, batch_size)
        self.deadline = deadline
        self.keep_alive = keep_alive
        self._clock = clock
        self._paused_until = 0.0

    def _request(self, path: str, payload: dict | None, timeout: float) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            f"{self.url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            answer = json.load(response)
        if not isinstance(answer, dict):
            raise TypeError("Unexpected response from the Ollama service.")
        return answer

    def _pause(self) -> None:
        self._paused_until = self._clock() + RETRY_AFTER

    @property
    def paused(self) -> bool:
        return self._clock() < self._paused_until

    def resume(self) -> None:
        self._paused_until = 0.0

    def unload(self) -> None:
        with suppress(*ERRORS):
            self._request("/api/generate", {"model": self.model, "keep_alive": 0}, UNLOAD_TIMEOUT)

    def available(self) -> bool:
        if self.paused:
            return False
        try:
            tags = self._request("/api/tags", None, CHECK_TIMEOUT)
        except ERRORS:
            self._pause()
            return False
        models = tags.get("models")
        names = {
            name
            for item in (models if isinstance(models, list) else [])
            if isinstance(item, dict)
            for name in (item.get("name"), item.get("model"))
            if isinstance(name, str)
        }
        if self.model not in names and f"{self.model}:latest" not in names:
            self._pause()
            return False
        return True

    def _payload(self, topic: str, passages: Sequence[str]) -> dict:
        return {
            "model": self.model,
            "messages": build_messages(topic, passages),
            "stream": False,
            "think": False,
            "format": ANSWER_SCHEMA,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0,
                "num_ctx": CONTEXT_TOKENS,
                "num_predict": MAX_ANSWER_TOKENS,
            },
        }

    def relevant(self, topic: str, documents: Sequence[tuple[int, str]]) -> set[int]:
        if not documents or not topic.strip() or not self.available():
            return set()
        end = self._clock() + self.deadline
        accepted: set[int] = set()
        for start in range(0, len(documents), self.batch_size):
            remaining = end - self._clock()
            if remaining <= 0:
                self._pause()
                break
            batch = documents[start : start + self.batch_size]
            try:
                answer = self._request(
                    "/api/chat",
                    self._payload(topic, [passage for _, passage in batch]),
                    remaining,
                )
            except ERRORS:
                self._pause()
                break
            message = answer.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            accepted.update(batch[index][0] for index in parse_selection(content, len(batch)))
        return accepted
