"""Layer 3b - Semantic graph extraction via AMR parsing.

The pivot-translated English text is parsed into an Abstract Meaning
Representation (AMR) graph with [amrlib](https://github.com/bjascob/amrlib).
The resulting graph encodes meaning as typed concepts and semantic roles,
independent of how the original sentence was phrased.
"""

from __future__ import annotations

import re
from functools import cached_property
from typing import List, Tuple

import networkx as nx

from .models import ensure_amr_model

CONCEPT_PATTERN = re.compile(r"\((\w+)\s*/\s*([a-zA-Z0-9\-]+)")
_HEAD_PATTERN = re.compile(r"\((\w+)\s*/\s*[a-zA-Z0-9\-]+")
_ROLE_PATTERN = re.compile(r":([A-Za-z0-9\-]+)\s+\(?(\w+)")


class AMRParser:
    """Parse English text into an AMR graph string using amrlib.

    The (large) sequence-to-graph model is loaded lazily on first use and, if
    absent, downloaded automatically via :func:`scu.models.ensure_amr_model`.
    """

    def __init__(self, model_dir: str | None = None):
        self._model_dir = model_dir

    @cached_property
    def _stog_model(self):
        import amrlib

        model_dir = self._model_dir or ensure_amr_model()
        return amrlib.load_stog_model(model_dir=model_dir)

    def to_amr(self, english_text: str) -> str:
        """Parse a single English sentence into its AMR graph representation."""
        graphs = self._stog_model.parse_sents([english_text])
        return graphs[0]


def parse_amr_to_graph(amr_string: str) -> Tuple[nx.DiGraph, List[Tuple[str, str]]]:
    """Extract a directed graph of AMR concepts and role-labeled edges.

    Nodes: AMR variable IDs with their concept label.
    Edges: semantic role edges (``:ARG0``, ``:ARG1``, ``:destination`` ...)
    between variable IDs.

    Returns ``(graph, concepts)`` where ``concepts`` is the list of
    ``(variable_id, concept_label)`` tuples found in the AMR string.
    """
    graph = nx.DiGraph()
    concepts = CONCEPT_PATTERN.findall(amr_string)
    for var_id, concept in concepts:
        graph.add_node(var_id, label=concept)

    var_ids = {var_id for var_id, _ in concepts}
    stack: List[str] = []
    for line in amr_string.splitlines():
        head_match = _HEAD_PATTERN.search(line)
        if head_match:
            stack.append(head_match.group(1))
        for role, target in _ROLE_PATTERN.findall(line):
            if stack and target in var_ids:
                graph.add_edge(stack[-1], target, role=role)

    return graph, concepts
