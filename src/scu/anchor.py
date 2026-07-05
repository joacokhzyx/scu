"""Layer 2 - Language-agnostic multilingual anchoring.

[LaBSE](https://huggingface.co/sentence-transformers/LaBSE) (Language-agnostic
BERT Sentence Embedding, Google Research) maps 109 languages into a shared
vector space, so that semantically equivalent sentences converge regardless of
source language. This provides the language-independent "anchor" required before
any structured parsing happens.
"""

from __future__ import annotations

from functools import cached_property
from typing import Iterable, Union

import numpy as np

DEFAULT_MODEL = "sentence-transformers/LaBSE"


class MultilingualAnchor:
    """Encode text from 109 languages into a shared embedding space (LaBSE).

    The underlying model is loaded lazily on first use, so importing this class
    is cheap and does not download any weights.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name)

    def encode(
        self, texts: Union[str, Iterable[str]], normalize: bool = True
    ) -> np.ndarray:
        """Encode a single string or an iterable of strings.

        Returns a 1-D vector for a single string, or a 2-D matrix otherwise.
        """
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        vectors = self._model.encode(batch, normalize_embeddings=normalize)
        return vectors[0] if single else vectors

    def similarity_matrix(self, sentences: Iterable[str]) -> np.ndarray:
        """Return the cosine-similarity matrix for a list of sentences."""
        embeddings = self.encode(sentences)
        return embeddings @ embeddings.T
