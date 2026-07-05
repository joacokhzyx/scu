# SCU: Semantic Comprehension Universal

**A prototype pipeline for language-, noise-, and error-agnostic meaning representation.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Status: Alpha](https://img.shields.io/badge/status-alpha-orange.svg)](#project-status)

> ⚠️ This is a **research prototype** intended for experimentation in Google
> Colab (T4 GPU recommended), not a production system.

## What is SCU?

SCU transforms any human-language input into a single, precise, disambiguated,
and contextual representation of meaning — **independent of language, phrasing,
or speaker errors**.

Given noisy input in any of ~100+ languages, it produces:

- a **language-agnostic anchor vector** (the meaning, as a point in shared space),
- an **English pivot translation**,
- a **typed semantic graph** (concepts + roles, as AMR),
- and a **structural consistency score** that makes ambiguity explicit instead of
  hiding it inside an opaque embedding.

## Architecture

| Layer | Function | Core technology |
|---|---|---|
| 1. Robust Normalization | Absorb surface noise (typos, repeated punctuation, spacing) | Regex-based preprocessing |
| 2. Multilingual Anchoring | Language-agnostic meaning vector | [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) (109 languages) |
| 3. Semantic Graph Extraction | Structured meaning as a typed graph (concepts + roles) | [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) pivot + AMR parsing ([`amrlib`](https://github.com/bjascob/amrlib)) |
| 4. Structural Consistency | Explicit detection of local semantic disagreement over graph edges | Sheaf-inspired edge disagreement score |

```
  raw text (any language, noisy)
          │
          ▼
  [1] normalize_input          → clean surface form
          │
          ├────► [2] LaBSE                → multilingual anchor vector
          │
          ▼
  [3a] NLLB-200 pivot          → English text
          │
          ▼
  [3b] amrlib parse            → AMR semantic graph (concepts + roles)
          │
          ▼
  [4] structural consistency   → sheaf-inspired agreement score
          │
          ▼
  MeaningRepresentation (unified, auditable output)
```

## Design rationale

Classical approaches to universal meaning representation failed for well-documented
reasons: hand-built knowledge bases (Cyc) do not scale, rule-based expert systems
are brittle outside their coverage, and the Semantic Web's ontology vision never
bridged natural language robustly. SCU avoids those failure modes by learning
representations from data, tolerating noisy input by design, and **making
ambiguity explicit** rather than hiding it inside an opaque embedding.

## Results (highlights)

Full numbers and reproduction details are in [`docs/RESULTS.md`](docs/RESULTS.md).

**Multilingual anchoring works cleanly.** Same-meaning sentences in Spanish,
English, and French cluster tightly while an unrelated sentence stays far apart:

```
            es      en      fr      unrel.
es  [ [ 1.000,  0.907,  0.979,  0.476 ],
en    [ 0.907,  1.000,  0.896,  0.486 ],
fr    [ 0.979,  0.896,  1.000,  0.461 ],
unr.  [ 0.476,  0.486,  0.461,  1.000 ] ]
```

**Typed meaning graphs are recovered from noisy multilingual input.** From the
Spanish sentence *"El perro corrió rápidamente hacia el parque porque tenía mucha
energía"*, SCU extracts a correct AMR graph rooted at `run-02` with `dog`,
`park`, `quick-02`, and a `cause-01 → have-03 → energy` chain.

**The structural consistency layer is still experimental.** In the current
prototype it does not yet discriminate coherent from incoherent sentences (both
score `1.0`); the causes and planned fixes are documented honestly in
[`docs/RESULTS.md`](docs/RESULTS.md) and the roadmap below.

## Installation

A CUDA-capable GPU (e.g. Colab T4) is strongly recommended. The first run
downloads several GB of model weights (LaBSE ~1.9 GB, NLLB-200 ~2.5 GB, AMR
parse model ~1.5 GB).

```bash
git clone https://github.com/joacokhzyx/scu.git
cd scu
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m spacy download en_core_web_sm
```

## Usage

### Python

```python
from scu import SCUPipeline

pipeline = SCUPipeline()
result = pipeline.understand("hey, el perro corrio rapido al parque xq tenia mucha energia")

print(result.pivot_translation)             # English pivot
print(result.concepts)                       # ['run-02', 'dog', 'park', ...]
print(result.structural_consistency_score)   # float | None
print(result.multilingual_anchor_vector.shape)
```

Use a different source language with FLORES-200 codes:

```python
result = pipeline.understand("What is the weather like today?", source_lang="eng_Latn")
```

### Command line

```bash
scu "como estas hoy"
scu "como estas hoy" --json
scu "What is the weather like today?" --source-lang eng_Latn --json
```

### Colab / notebook

The original annotated experiment lives in
[`notebooks/scu_prototype.ipynb`](notebooks/scu_prototype.ipynb) and runs
top-to-bottom on a Colab T4.

## Repository layout

```
scu/
├─ src/scu/
│  ├─ normalize.py      # Layer 1 - surface normalization
│  ├─ anchor.py         # Layer 2 - LaBSE multilingual anchoring
│  ├─ translate.py      # Layer 3a - NLLB-200 English pivot
│  ├─ amr.py            # Layer 3b - AMR parsing + graph extraction
│  ├─ consistency.py    # Layer 4 - sheaf-inspired consistency score
│  ├─ models.py         # AMR model download/extraction helper
│  ├─ pipeline.py       # end-to-end SCUPipeline + MeaningRepresentation
│  └─ cli.py            # `scu` command-line entry point
├─ examples/            # runnable demos
├─ tests/               # model-free unit tests
├─ notebooks/           # original Colab prototype
├─ docs/RESULTS.md      # full, reproducible results
└─ ...
```

## Project status

Alpha / research prototype. Layers 1–3 are functional; Layer 4 is an open problem.

## Known limitations and next steps

- **Structural consistency layer (highest priority).** Rebuild `parse_amr_to_graph`
  on a real AMR traversal (e.g. `penman`) so edges connect true head→child pairs
  instead of self-loops, then replace the cosine average with a proper
  Hodge-Laplacian / learned restriction-map formulation from the cellular sheaf
  literature.
- **Translation pivot loss.** English-pivoting introduces artifacts and can drop
  clauses or localize named entities; a native multilingual AMR parser would
  remove this dependency entirely (and the NLLB non-commercial constraint with it).
- **No explicit word-sense disambiguation.** Concepts are grounded only through
  AMR's PropBank framesets; integrating BabelNet or multilingual WordNet would
  add fine-grained sense grounding.
- **Single-sentence scope.** Document-level context (coreference, discourse
  relations) is not yet modeled.

## License and attribution

SCU's code is released under the [MIT License](LICENSE). It builds on open-source
models with their own licenses — notably **NLLB-200 is CC-BY-NC-4.0
(non-commercial)**. Review [`NOTICE.md`](NOTICE.md) before redistribution or any
commercial use.

Built on: [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) (Google
Research), [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M)
(Meta AI), and [`amrlib`](https://github.com/bjascob/amrlib) (Brad Jascob).

## Citation

See [`CITATION.cff`](CITATION.cff).
