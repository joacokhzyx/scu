"""Lightweight tests for the dependency-free normalization layer.

These run without downloading any models:

    pip install pytest
    pytest
"""

from scu import normalize_input


def test_collapses_repeated_punctuation():
    assert normalize_input("hey howww are you today??") == "hey howww are you today?"


def test_collapses_whitespace():
    assert normalize_input("como  estas   hoy") == "como estas hoy"


def test_strips_surrounding_whitespace():
    assert normalize_input("  hola mundo  ") == "hola mundo"


def test_leaves_clean_text_untouched():
    assert normalize_input("Comment \u00e7a va aujourd'hui?") == "Comment \u00e7a va aujourd'hui?"
