import pytest

from dirseek.indexer.chunker import TextChunk, chunk_structured, chunk_text


def fake_tokenize(text: str) -> list[int]:
    return [int(value) for value in text.split()]


def fake_detokenize(tokens: list[int]) -> str:
    return " ".join(str(token) for token in tokens)


def make_text(count: int) -> str:
    return " ".join(str(i) for i in range(count))


def test_empty_text_returns_no_chunks():
    assert chunk_text("", fake_tokenize, fake_detokenize) == []


def test_whitespace_returns_no_chunks():
    assert chunk_text("   \n\t", fake_tokenize, fake_detokenize) == []


def test_small_text_produces_one_chunk():
    result = chunk_text(
        "1 2 3",
        fake_tokenize,
        fake_detokenize,
        max_tokens=5,
        overlap_tokens=1,
    )

    assert result == [
        TextChunk(index=0, text="1 2 3", token_count=3)
    ]


def test_exact_limit_produces_one_chunk():
    result = chunk_text(
        make_text(5),
        fake_tokenize,
        fake_detokenize,
        max_tokens=5,
        overlap_tokens=1,
    )

    assert len(result) == 1
    assert result[0].token_count == 5


def test_large_text_produces_multiple_chunks():
    result = chunk_text(
        make_text(12),
        fake_tokenize,
        fake_detokenize,
        max_tokens=5,
        overlap_tokens=2,
    )

    assert len(result) == 4
    assert [chunk.index for chunk in result] == [0, 1, 2, 3]
    assert all(chunk.token_count <= 5 for chunk in result)


def test_chunks_have_correct_overlap():
    result = chunk_text(
        make_text(8),
        fake_tokenize,
        fake_detokenize,
        max_tokens=5,
        overlap_tokens=2,
    )

    assert result[0].text == "0 1 2 3 4"
    assert result[1].text == "3 4 5 6 7"


def test_chunking_without_overlap():
    result = chunk_text(
        make_text(10),
        fake_tokenize,
        fake_detokenize,
        max_tokens=4,
        overlap_tokens=0,
    )

    assert [chunk.token_count for chunk in result] == [4, 4, 2]

    assert [chunk.text for chunk in result] == [
        "0 1 2 3",
        "4 5 6 7",
        "8 9",
    ]


@pytest.mark.parametrize(
    ("max_tokens", "overlap_tokens"),
    [
        (0, 0),
        (-1, 0),
        (5, -1),
        (5, 5),
        (5, 6),
    ],
)
def test_invalid_chunk_settings(max_tokens, overlap_tokens):
    with pytest.raises(ValueError):
        chunk_text(
            "1 2 3",
            fake_tokenize,
            fake_detokenize,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )


def test_default_chunk_settings():
    result = chunk_text(
        make_text(600),
        fake_tokenize,
        fake_detokenize,
    )

    assert len(result) == 2
    assert result[0].token_count == 512
    assert result[1].token_count == 152

    first_tokens = fake_tokenize(result[0].text)
    second_tokens = fake_tokenize(result[1].text)

    assert first_tokens[-64:] == second_tokens[:64]


def _words(text):
    return text.split()


def _join(tokens):
    return " ".join(tokens)


def test_structured_chunks_keep_sentences_whole():
    text = "Prva rečenica ovdje. Druga rečenica tu.\n\nNovi pasus počinje. Kraj teksta."

    chunks = chunk_structured(text, _words, _join, max_tokens=4, overlap_tokens=0)

    assert [chunk.text for chunk in chunks] == [
        "Prva rečenica ovdje.",
        "Druga rečenica tu.",
        "Novi pasus počinje.",
        "Kraj teksta.",
    ]


def test_structured_chunks_pack_and_overlap():
    text = "a b. c d. e f. g h."

    chunks = chunk_structured(text, _words, _join, max_tokens=4, overlap_tokens=2)

    assert [chunk.text for chunk in chunks] == ["a b. c d.", "c d. e f.", "e f. g h."]
    assert all(chunk.token_count <= 4 for chunk in chunks)


def test_structured_chunks_split_oversized_sentence():
    text = " ".join(f"w{i}" for i in range(10))

    chunks = chunk_structured(text, _words, _join, max_tokens=4, overlap_tokens=1)

    assert all(chunk.token_count <= 4 for chunk in chunks)
    assert chunks[0].text == "w0 w1 w2 w3"
    assert chunks[-1].text.endswith("w9")


def test_structured_chunks_ignore_blank_text():
    assert chunk_structured(" \n\n ", _words, _join) == []


def test_structured_chunks_keep_code_lines_and_indentation():
    text = (
        "Primjer funkcije. Pogledajte kod.\n\n"
        "def zbir(a, b):\n    if a:\n        return a + b\n    return b"
    )

    chunks = chunk_structured(text, _words, _join, max_tokens=50, overlap_tokens=0)

    assert [chunk.text for chunk in chunks] == [text]


def test_structured_chunks_keep_fenced_blocks_across_blank_lines():
    text = "Uvod.\n\n```\nx = 1\n\ny = 2\n```\n\nKraj teksta.\nNastavak"

    chunks = chunk_structured(text, _words, _join, max_tokens=50, overlap_tokens=0)

    assert chunks[0].text == "Uvod.\n\n```\nx = 1\n\ny = 2\n```\n\nKraj teksta. Nastavak"


def test_structured_chunks_split_long_code_by_lines():
    lines = [f"    korak{i} = obradi(korak{i - 1});" for i in range(1, 9)]
    text = "\n".join(["void main() {", *lines, "}"])

    chunks = chunk_structured(text, _words, _join, max_tokens=12, overlap_tokens=0)

    assert len(chunks) > 1
    assert all(chunk.token_count <= 12 for chunk in chunks)
    assert chunks[0].text.startswith("void main() {\n    korak1 = obradi(korak0);")
    assert chunks[1].text.startswith("    korak")
    assert "\n".join(chunk.text for chunk in chunks) == text
