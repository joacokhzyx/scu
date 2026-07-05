# Results

All numbers below were produced in Google Colab (T4 GPU) and are reproduced from
the saved outputs of `notebooks/scu_prototype.ipynb`. They are meant to be
honest and reproducible, including the parts that still need work.

## Layer 1 - Robust normalization

| Input | Output |
|---|---|
| `hey howww are you today??` | `hey howww are you today?` |
| `Comment ça va aujourd'hui?` | `Comment ça va aujourd'hui?` |
| `como  estas   hoy` | `como estas hoy` |

Repeated punctuation and inconsistent spacing are collapsed; genuine content
(including informal spelling like `howww`) is preserved for downstream models.

## Layer 2 - Multilingual anchoring (LaBSE) ✅ strong result

Cosine-similarity matrix for four sentences (rows/cols 0-2 share the same
meaning across Spanish / English / French; row/col 3 is unrelated):

```
            es      en      fr      unrel.
es  [ [ 1.000,  0.907,  0.979,  0.476 ],
en    [ 0.907,  1.000,  0.896,  0.486 ],
fr    [ 0.979,  0.896,  1.000,  0.461 ],
unr.  [ 0.476,  0.486,  0.461,  1.000 ] ]
```

Same-meaning sentences cluster tightly (0.90-0.98) across three languages, while
the unrelated sentence sits far lower (0.46-0.49). This cleanly validates the
language-agnostic anchor.

## Layer 3 - Pivot translation + AMR extraction ✅ works

Input (es): `El perro corrió rápidamente hacia el parque porque tenía mucha energía.`

Pivot translation (NLLB-200): `The dog ran quickly to the park because he had a lot of energy.`

AMR graph (amrlib, `parse_xfm_bart_large`):

```
(r / run-02
      :ARG0 (d / dog)
      :ARG1 (p / park)
      :ARG1-of (q / quick-02)
      :ARG1-of (c / cause-01
            :ARG0 (h / have-03
                  :ARG0 d
                  :ARG1 (e / energy
                        :quant (l / lot)))))
```

Concepts extracted: `run-02, dog, park, quick-02, cause-01, have-03, energy, lot`.
The structured, typed meaning graph is recovered correctly from noisy Spanish
input.

> Note: NLLB occasionally localizes named entities during pivoting (e.g. it
> rendered “San Luis” as “St. Louis” in one test). This is expected translation
> behaviour and a known cost of the English-pivot design.

## Layer 4 - Structural consistency ⚠️ experimental / not yet discriminative

This is the layer that still needs work, and we report it transparently.

| Example | Sentence | Score |
|---|---|---|
| Coherent | `hey, el perro corrio rapido al parque xq tenia mucha energia` | `1.0` |
| Incoherent | `el perro voló nadando hacia el parque` ("the dog flew swimming to the park") | `1.0` |

The design goal is for the incoherent sentence to score **lower** than the
coherent one. In the current prototype both score `1.0`, so the layer does not
yet discriminate. Two root causes are known:

1. **Edge extraction produces mostly self-loops.** The regex/stack traversal in
   `parse_amr_to_graph` frequently links a node to itself instead of to its true
   parent, so most "edges" compare a concept with itself (cosine = 1.0). A
   proper AMR traversal (e.g. via `penman`) would build correct head->child
   edges.
2. **Lossy pivot on the coherent example.** NLLB dropped the causal clause,
   translating the coherent sentence as "Hey, the dog ran fast to the park.",
   which removes the concepts the score was meant to relate.

See the roadmap in the README for the planned fixes (correct AMR graph
construction and a proper Hodge-Laplacian / restriction-map formulation).

## Summary

- **Layers 1-3 deliver on their promise:** robust normalization, strong
  language-agnostic anchoring, and accurate typed-graph extraction from noisy,
  multilingual input.
- **Layer 4 is an open research problem** in this prototype and is the clearest
  next contribution.
