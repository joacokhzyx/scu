"""Reproduce the multilingual anchoring result (Layer 2, no GPU needed).

    python examples/multilingual_anchor.py

Semantically equivalent sentences (rows 0-2) should show high mutual similarity
and clearly lower similarity with the unrelated sentence (row 3).
"""

import numpy as np

from scu import MultilingualAnchor

SENTENCES = [
    "\u00bfQu\u00e9 tiempo hace hoy?",       # es
    "What is the weather like today?",  # en
    "Quel temps fait-il aujourd'hui?",  # fr
    "What is your name?",               # unrelated
]


def main() -> None:
    anchor = MultilingualAnchor()
    similarity = anchor.similarity_matrix(SENTENCES)
    print(np.round(similarity, 3))


if __name__ == "__main__":
    main()
