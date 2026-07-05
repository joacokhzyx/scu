"""Layer 4 - Structural consistency (sheaf-inspired).

Instead of hiding ambiguity inside an opaque embedding, this layer makes it
explicit. Each AMR node receives a contextual embedding (a "stalk", in cellular
sheaf terminology), and disagreement is measured **only between nodes connected
by an actual semantic role edge** - not between every pair of concepts.

This is a deliberate correction over naive "average pairwise similarity":
unrelated concepts (e.g. ``dog`` and ``energy``) are *expected* to have low
similarity in a coherent sentence and should not be flagged. What should be
flagged is high disagreement between concepts that are directly and semantically
linked - a genuine signal of ambiguity or contradiction.

See ``docs/RESULTS.md`` for the current empirical behaviour and known
limitations of this experimental score.
"""

from __future__ import annotations

from typing import Optional

import networkx as nx
import numpy as np


def structural_consistency_score(graph: nx.DiGraph, embedder) -> Optional[float]:
    """Average cosine agreement between AMR concepts joined by a role edge.

    A low score signals ambiguity or contradiction between directly related
    concepts. Returns ``None`` when the graph has no role edges.

    ``embedder`` is any object exposing an ``encode(list_of_str)`` method that
    returns L2-normalized vectors (e.g. :class:`scu.anchor.MultilingualAnchor`).
    """
    labels = nx.get_node_attributes(graph, "label")
    edges = list(graph.edges())
    if not edges:
        return None

    unique_labels = list(set(labels.values()))
    encoded = embedder.encode(unique_labels, normalize=True)
    label_embeddings = dict(zip(unique_labels, encoded))

    similarities = []
    for src, dst in edges:
        sim = float(label_embeddings[labels[src]] @ label_embeddings[labels[dst]])
        similarities.append(sim)

    return round(float(np.mean(similarities)), 3)
