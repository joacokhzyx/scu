"""Minimal end-to-end demo of the SCU pipeline.

Run after installing the package (``pip install -e .``):

    python examples/demo.py

The first run downloads several GB of model weights (LaBSE, NLLB-200, and the
AMR parse model), so a GPU and a good connection are recommended.
"""

from scu import SCUPipeline


def main() -> None:
    pipeline = SCUPipeline()

    print("=== Coherent example ===")
    coherent = pipeline.understand(
        "hey, el perro corrio rapido al parque xq tenia mucha energia"
    )
    for key, value in coherent.summary().items():
        print(f"{key}: {value}")

    print("\n=== Incoherent example (sanity check) ===")
    incoherent = pipeline.understand("el perro vol\u00f3 nadando hacia el parque")
    print("pivot_translation:", incoherent.pivot_translation)
    print("concepts:", incoherent.concepts)
    print("structural_consistency_score:", incoherent.structural_consistency_score)


if __name__ == "__main__":
    main()
