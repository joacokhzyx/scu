"""Layer 3a - Pivot translation to English (NLLB-200).

There is no mature multilingual AMR parser, so the pipeline pivots to English
first using [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M)
(Meta AI, 200 languages) and parses the English text downstream.
"""

from __future__ import annotations

from functools import cached_property

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"


class PivotTranslator:
    """Pivot-translate arbitrary input text into English using NLLB-200.

    Model and tokenizer are loaded lazily on first use.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name

    @cached_property
    def _tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.model_name)

    @cached_property
    def _model(self):
        from transformers import AutoModelForSeq2SeqLM

        return AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def to_english(
        self, text: str, src_lang: str = "spa_Latn", max_length: int = 100
    ) -> str:
        """Translate ``text`` (in ``src_lang``) into English.

        ``src_lang`` uses NLLB's FLORES-200 codes, e.g. ``spa_Latn`` (Spanish),
        ``fra_Latn`` (French), ``eng_Latn`` (English).
        """
        self._tokenizer.src_lang = src_lang
        inputs = self._tokenizer(text, return_tensors="pt")
        forced_bos = self._tokenizer.convert_tokens_to_ids("eng_Latn")
        output = self._model.generate(
            **inputs, forced_bos_token_id=forced_bos, max_length=max_length
        )
        return self._tokenizer.decode(output[0], skip_special_tokens=True)
