import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?…:;])\s+")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_CODE_LINE = re.compile(
    r"^\s{2,}\S|[{};]\s*$|^\s*[}\])]|^\s*(?:#include\b|import\s|from\s+\S+\s+import\s"
    r"|def\s|class\s|public\s|private\s|return\b|(?:if|for|while)\s*\()"
)


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    token_count: int


def chunk_text(
    text: str,
    tokenize: Callable[[str], Sequence[int]],
    detokenize: Callable[[Sequence[int]], str],
    max_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[TextChunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be a positive number.")

    if overlap_tokens < 0:
        raise ValueError("overlap_tokens cannot be negative.")

    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens.")

    if not text.strip():
        return []

    tokens = list(tokenize(text))

    if not tokens:
        return []

    chunks: list[TextChunk] = []
    step = max_tokens - overlap_tokens

    for start in range(0, len(tokens), step):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]

        if not chunk_tokens:
            break

        chunk_content = detokenize(chunk_tokens)

        if chunk_content.strip():
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text=chunk_content,
                    token_count=len(chunk_tokens),
                )
            )

        if end == len(tokens):
            break

    return chunks


def chunk_words(
    text: str,
    max_words: int = 250,
) -> list[TextChunk]:
    if max_words <= 0:
        raise ValueError("max_words must be a positive number.")

    words = text.split()

    return [
        TextChunk(
            index=index,
            text=" ".join(words[start:start + max_words]),
            token_count=len(words[start:start + max_words]),
        )
        for index, start in enumerate(range(0, len(words), max_words))
    ]


def _is_code(lines: list[str]) -> bool:
    return len(lines) >= 2 and 2 * sum(bool(_CODE_LINE.search(line)) for line in lines) >= len(
        lines
    )


def _split_units(text: str) -> list[tuple[str, str]]:
    units = []
    in_fence = False
    for paragraph in _PARAGRAPH_BREAK.split(text):
        lines = [line.rstrip() for line in paragraph.split("\n") if line.strip()]
        if not lines:
            continue
        fences = sum(bool(_FENCE.match(line)) for line in lines)
        if in_fence or fences or _is_code(lines):
            units.extend(
                ("\n" if position else "\n\n", line) for position, line in enumerate(lines)
            )
        else:
            sentences = [
                part for part in _SENTENCE_END.split(" ".join(paragraph.split())) if part
            ]
            units.extend(
                (" " if position else "\n\n", sentence)
                for position, sentence in enumerate(sentences)
            )
        if fences % 2:
            in_fence = not in_fence
    return units


def chunk_structured(
    text: str,
    tokenize: Callable[[str], Sequence[int]],
    detokenize: Callable[[Sequence[int]], str],
    max_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[TextChunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be a positive number.")

    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be between 0 and max_tokens.")

    pieces: list[tuple[str, str, int]] = []
    for separator, unit in _split_units(text):
        count = len(tokenize(unit))
        if count <= max_tokens:
            pieces.append((separator, unit, count))
            continue
        for index, window in enumerate(
            chunk_text(unit, tokenize, detokenize, max_tokens, overlap_tokens)
        ):
            pieces.append((separator if index == 0 else " ", window.text, window.token_count))

    groups: list[list[tuple[str, str, int]]] = []
    current: list[tuple[str, str, int]] = []
    current_tokens = 0

    for piece in pieces:
        if current and current_tokens + piece[2] > max_tokens:
            groups.append(current)
            overlap: list[tuple[str, str, int]] = []
            overlap_count = 0
            for previous in reversed(current):
                if overlap_count + previous[2] > overlap_tokens:
                    break
                overlap.insert(0, previous)
                overlap_count += previous[2]
            if overlap_count + piece[2] > max_tokens:
                overlap, overlap_count = [], 0
            current, current_tokens = overlap, overlap_count
        current.append(piece)
        current_tokens += piece[2]

    if current:
        groups.append(current)

    chunks: list[TextChunk] = []
    for group in groups:
        content = "".join(
            (separator if position else "") + unit
            for position, (separator, unit, _count) in enumerate(group)
        ).rstrip()
        if content.strip():
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text=content,
                    token_count=len(tokenize(content)),
                )
            )

    return chunks
