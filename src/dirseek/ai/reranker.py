from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np

from dirseek.ai.embeddings import precision_kwargs, resolve_device
from dirseek.ai.placement import GpuPlacement, uses_gpu

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 512


class Reranker:
    def __init__(self, model, placement: GpuPlacement | None = None) -> None:
        self.model = model
        self.placement = placement

    @classmethod
    def load(
        cls,
        model_name: str = RERANKER_MODEL,
        device: str = "auto",
        offline: bool = True,
    ) -> "Reranker":
        from sentence_transformers import CrossEncoder

        device = resolve_device(device)
        model = CrossEncoder(
            model_name,
            device="cpu" if uses_gpu(device) else device,
            max_length=MAX_LENGTH,
            local_files_only=offline,
            model_kwargs=precision_kwargs(device),
        )
        return cls(model, GpuPlacement(model, device) if uses_gpu(device) else None)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.empty(0, dtype=np.float32)
        import torch

        with nullcontext() if self.placement is None else self.placement.use():
            scores = self.model.predict(
                [(query, passage) for passage in passages],
                batch_size=8,
                show_progress_bar=False,
                activation_fn=torch.nn.Sigmoid(),
            )
        return np.asarray(scores, dtype=np.float32).reshape(-1)
