# Third-party components and model licenses

The SCU **code** in this repository is released under the MIT License (see
`LICENSE`). However, at runtime SCU downloads and uses several third-party
models, each with its own license. **You are responsible for reviewing and
complying with these licenses before redistribution or any commercial use.**

| Component | Author | License | Notes |
|---|---|---|---|
| [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) | Google Research | Apache-2.0 | Multilingual sentence embeddings |
| [NLLB-200 (distilled-600M)](https://huggingface.co/facebook/nllb-200-distilled-600M) | Meta AI | **CC-BY-NC-4.0** | **Non-commercial only** |
| [amrlib](https://github.com/bjascob/amrlib) | Brad Jascob | MIT | AMR parsing library |
| [amrlib-models (parse_xfm_bart_large)](https://github.com/bjascob/amrlib-models) | Brad Jascob | See model card | Model weights fetched at runtime |
| [spaCy `en_core_web_sm`](https://github.com/explosion/spacy-models) | Explosion AI | MIT | English tokenization |

> **Important:** NLLB-200 is licensed CC-BY-NC-4.0, which restricts use to
> **non-commercial** purposes. As long as SCU depends on NLLB for the pivot
> translation step, any deployment must respect that restriction. Replacing the
> pivot with a permissively licensed or native multilingual parser would remove
> this limitation (see the roadmap in the README).
