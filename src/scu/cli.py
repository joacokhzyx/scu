"""Command-line interface: ``scu "your sentence"`` or ``python -m scu ...``."""

from __future__ import annotations

import argparse
import json

from .pipeline import SCUPipeline


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="scu",
        description="Semantic Comprehension Universal - meaning representation pipeline",
    )
    parser.add_argument("text", help="Input text in any supported language")
    parser.add_argument(
        "--source-lang",
        default="spa_Latn",
        help="NLLB (FLORES-200) source language code, e.g. spa_Latn, eng_Latn (default: spa_Latn)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the full result as JSON"
    )
    args = parser.parse_args(argv)

    pipeline = SCUPipeline()
    result = pipeline.understand(args.text, source_lang=args.source_lang)
    summary = result.summary()

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    else:
        for key, value in summary.items():
            print(f"--- {key} ---")
            print(value, "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
