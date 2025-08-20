from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked = last_hidden_state * mask
    summed = torch.sum(masked, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class TextEmbedder:
    def __init__(
        self,
        model_name: str,
        use_sentence_transformers: bool = False,
        device: Optional[str] = None,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.use_sentence_transformers = use_sentence_transformers
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._sbert_model = None
        self._tokenizer = None
        self._model = None

        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._sbert_model = SentenceTransformer(self.model_name, device=self.device)
            except Exception:
                # Fall back to Transformers if ST model is unavailable/incompatible
                self.use_sentence_transformers = False

        if not self.use_sentence_transformers:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.eval()
            self._model.to(self.device)

    @torch.inference_mode()
    def encode(self, texts: Iterable[str], batch_size: int = 16, normalize: bool = True) -> np.ndarray:
        texts_list: List[str] = [t if isinstance(t, str) else str(t) for t in texts]
        if len(texts_list) == 0:
            return np.zeros((0, 768), dtype=np.float32)

        if self.use_sentence_transformers and self._sbert_model is not None:
            embeddings = self._sbert_model.encode(
                texts_list,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=False,
            )
            return embeddings.astype(np.float32, copy=False)

        assert self._tokenizer is not None and self._model is not None

        all_embeddings: List[np.ndarray] = []
        for start in range(0, len(texts_list), batch_size):
            batch = texts_list[start : start + batch_size]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self._model(**inputs)
            token_embeddings = outputs.last_hidden_state
            sentence_embeddings = _mean_pool(token_embeddings, inputs["attention_mask"])  # [B, H]

            if normalize:
                sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)

            all_embeddings.append(sentence_embeddings.detach().cpu().numpy().astype(np.float32, copy=False))

        return np.vstack(all_embeddings)
