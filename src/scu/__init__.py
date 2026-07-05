"""SCU: Semantic Comprehension Universal.

A prototype pipeline for language-, noise-, and error-agnostic meaning
representation. It transforms any human-language input into a single,
disambiguated, contextual representation of meaning, independent of language,
phrasing, or speaker errors.

See the README for the architecture and usage details.
"""

from .amr import AMRParser, parse_amr_to_graph
from .anchor import MultilingualAnchor
from .consistency import structural_consistency_score
from .normalize import normalize_input
from .pipeline import MeaningRepresentation, SCUPipeline
from .translate import PivotTranslator

__all__ = [
    "AMRParser",
    "parse_amr_to_graph",
    "MultilingualAnchor",
    "structural_consistency_score",
    "normalize_input",
    "MeaningRepresentation",
    "SCUPipeline",
    "PivotTranslator",
]

__version__ = "0.1.0"
