"""End-to-end SCU pipeline.

The four layers combine into a single, auditable output object: a multilingual
anchor vector, a pivot translation, a typed semantic graph, and a structural
consistency score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .amr import AMRParser, parse_amr_to_graph
from .anchor import MultilingualAnchor
from .consistency import structural_consistency_score
from .normalize import normalize_input
from .translate import PivotTranslator


@dataclass
class MeaningRepresentation:
    """Unified, disambiguated meaning representation for one input."""

    original_text: str
    normalized_text: str
    multilingual_anchor_vector: np.ndarray
    pivot_translation: str
    semantic_graph_amr: str
    concepts: List[str]
    structural_consistency_score: Optional[float]

    def summary(self) -> dict:
        """Return a JSON-friendly view (omits the raw anchor vector)."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if key != "multilingual_anchor_vector"
        }


class SCUPipeline:
    """Compose the four SCU layers into a single meaning-representation step.

    Components are injectable for testing and reuse; by default each is created
    with its standard model and loaded lazily on first use.
    """

    def __init__(
        self,
        anchor: MultilingualAnchor | None = None,
        translator: PivotTranslator | None = None,
        amr_parser: AMRParser | None = None,
    ):
        self.anchor = anchor or MultilingualAnchor()
        self.translator = translator or PivotTranslator()
        self.amr_parser = amr_parser or AMRParser()

    def understand(
        self, text: str, source_lang: str = "spa_Latn"
    ) -> MeaningRepresentation:
        """Run the full pipeline: normalize -> anchor -> translate -> AMR -> score."""
        normalized = normalize_input(text)
        anchor_vector = self.anchor.encode(normalized)
        english = self.translator.to_english(normalized, src_lang=source_lang)
        amr_graph = self.amr_parser.to_amr(english)
        graph_nx, concepts = parse_amr_to_graph(amr_graph)
        consistency = structural_consistency_score(graph_nx, self.anchor)

        return MeaningRepresentation(
            original_text=text,
            normalized_text=normalized,
            multilingual_anchor_vector=anchor_vector,
            pivot_translation=english,
            semantic_graph_amr=amr_graph,
            concepts=[concept for _, concept in concepts],
            structural_consistency_score=consistency,
        )
