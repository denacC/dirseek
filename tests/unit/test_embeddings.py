import numpy as np
import pytest

from dirseek.ai.embeddings import EmbeddingEngine


class FakeTokenizer:
    def encode(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=True,
    ):
        tokens = [ord(char) for char in text]

        if add_special_tokens:
            return [1, *tokens, 2]

        return tokens

    def decode(
        self,
        tokens,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    ):
        return "".join(chr(token) for token in tokens)


class FakeModel:
    max_seq_length = 512

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.last_input = None

    def get_embedding_dimension(self):
        return 384

    def encode(self, texts, **kwargs):
        self.last_input = texts

        if isinstance(texts, str):
            vector = np.zeros(384, dtype=np.float32)
            vector[0] = 1.0
            return vector

        result = np.zeros((len(texts), 384), dtype=np.float32)
        result[:, 0] = 1.0
        return result


@pytest.fixture
def engine():
    return EmbeddingEngine(FakeModel(), "intfloat/multilingual-e5-small")


def test_empty_document_returns_no_chunks(engine):
    assert engine.chunk_document("") == []


def test_document_is_split_into_chunks(engine):
    chunks = engine.chunk_document("A" * 700)

    assert len(chunks) == 3
    assert [chunk.token_count for chunk in chunks] == [
        350,
        350,
        100,
    ]


def test_chunks_respect_model_limit(engine):
    chunks = engine.chunk_document("A" * 1000)

    for chunk in chunks:
        count = engine._check_input_length(
            "passage: " + chunk.text
        )
        assert count <= 512


def test_document_embeddings_have_correct_shape(engine):
    vectors = engine.encode_documents([
        "Računarske mreže",
        "Baze podataka",
    ])

    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert engine.model.last_input == [
        "passage: Računarske mreže",
        "passage: Baze podataka",
    ]


def test_query_embedding_has_correct_shape(engine):
    vector = engine.encode_query("računarske mreže")

    assert vector.shape == (384,)
    assert vector.dtype == np.float32
    assert engine.model.last_input == "query: računarske mreže"


def test_empty_documents_return_empty_matrix(engine):
    vectors = engine.encode_documents([])

    assert vectors.shape == (0, 384)
    assert vectors.dtype == np.float32


def test_empty_query_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.encode_query("   ")


def test_empty_document_segment_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.encode_documents([""])


def test_oversized_document_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.encode_documents(["A" * 600])


def test_oversized_query_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.encode_query("A" * 600)
