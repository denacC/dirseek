import threading
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from dirseek.ai.placement import GpuPlacement, uses_gpu
from dirseek.indexer.chunker import TextChunk, chunk_structured


@dataclass(frozen=True)
class ModelProfile:
    query_prefix: str
    passage_prefix: str
    chunk_tokens: int
    overlap_tokens: int
    max_tokens: int


E5_PROFILE = ModelProfile("query: ", "passage: ", 350, 50, 512)

PROFILES = {
    "BAAI/bge-m3": ModelProfile("", "", 256, 32, 8192),
    "intfloat/multilingual-e5-small": E5_PROFILE,
    "intfloat/multilingual-e5-base": E5_PROFILE,
    "intfloat/multilingual-e5-large": E5_PROFILE,
}

MODEL_NAME = "BAAI/bge-m3"


def precision_kwargs(device: str) -> dict:
    if not uses_gpu(device):
        return {}
    import torch

    return {"torch_dtype": torch.float16}


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class EmbeddingEngine:
    def __init__(
        self,
        model: SentenceTransformer,
        model_name: str = MODEL_NAME,
        placement: GpuPlacement | None = None,
    ) -> None:
        if model_name not in PROFILES:
            raise ValueError(f"Unsupported embedding model: {model_name}")
        self.model = model
        self.model_name = model_name
        self.profile = PROFILES[model_name]
        self.tokenizer = model.tokenizer
        self.placement = placement
        self._lock = threading.RLock()

    @classmethod
    def load(
        cls,
        model_name: str = MODEL_NAME,
        device: str = "auto",
        offline: bool = True,
    ) -> "EmbeddingEngine":
        device = resolve_device(device)
        model = SentenceTransformer(
            model_name,
            device="cpu" if uses_gpu(device) else device,
            local_files_only=offline,
            model_kwargs=precision_kwargs(device),
        )
        placement = GpuPlacement(model, device) if uses_gpu(device) else None
        return cls(model, model_name, placement)

    def _placed(self, upload: bool):
        if self.placement is None:
            return nullcontext()
        return self.placement.use(upload)

    def tokenize(self, text: str) -> list[int]:
        with self._lock:
            return self.tokenizer.encode(
                text,
                add_special_tokens=False,
                verbose=False,
            )

    def detokenize(self, tokens: Sequence[int]) -> str:
        with self._lock:
            return self.tokenizer.decode(
                list(tokens),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )

    def _check_input_length(self, text: str) -> int:
        with self._lock:
            token_count = len(
                self.tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False,
                )
            )

        limit = min(self.profile.max_tokens, self.model.max_seq_length)

        if token_count > limit:
            raise ValueError(
                f"Input has {token_count} tokens, "
                f"but at most {limit} are allowed."
            )

        return token_count

    def chunk_document(self, text: str) -> list[TextChunk]:
        return chunk_structured(
            text=text,
            tokenize=self.tokenize,
            detokenize=self.detokenize,
            max_tokens=self.profile.chunk_tokens,
            overlap_tokens=self.profile.overlap_tokens,
        )

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            dimension = self.model.get_embedding_dimension()
            return np.empty((0, dimension), dtype=np.float32)

        passages = []

        for text in texts:
            if not text.strip():
                raise ValueError("Segment text cannot be empty.")

            passage = self.profile.passage_prefix + text
            self._check_input_length(passage)
            passages.append(passage)

        with self._lock, self._placed(upload=True):
            vectors = self.model.encode(
                passages,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=16,
            )

        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if not query.strip():
            raise ValueError("The query cannot be empty.")

        prepared_query = self.profile.query_prefix + query
        self._check_input_length(prepared_query)

        with self._lock, self._placed(upload=False):
            vector = self.model.encode(
                prepared_query,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        return np.asarray(vector, dtype=np.float32)
