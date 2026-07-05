"""Layer 1 - Robust input normalization.

Surface noise (repeated punctuation, inconsistent spacing) is removed before
any semantic processing. Speaker errors and informal phrasing are intentionally
*not* corrected here; they are handled downstream by the multilingual anchoring
and translation models, which are trained on noisy real-world text.
"""

import re

_WHITESPACE_RE = re.compile(r"\s+")
_REPEATED_PUNCT_RE = re.compile(r"([!?.,])\1+")


def normalize_input(text: str) -> str:
    """Normalize whitespace and collapse repeated punctuation.

    >>> normalize_input("hey howww are you today??")
    'hey howww are you today?'
    >>> normalize_input("como  estas   hoy")
    'como estas hoy'
    """
    text = text.strip()
    text = _WHITESPACE_RE.sub(" ", text)
    text = _REPEATED_PUNCT_RE.sub(r"\1", text)
    return text
