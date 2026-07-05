# Contributing to SCU

Thanks for your interest! SCU is an early-stage research prototype, so
contributions, experiments, and critical feedback are all welcome.

## Development setup

```bash
git clone https://github.com/joacokhzyx/scu.git
cd scu
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

## Running tests

The normalization layer has model-free unit tests:

```bash
pytest
```

End-to-end tests require the full model stack (LaBSE, NLLB-200, AMR) and a GPU.

## Guidelines

- Keep each pipeline layer self-contained (`normalize`, `anchor`, `translate`,
  `amr`, `consistency`) and loadable without side effects at import time.
- Models are heavy: keep them lazily loaded, and never commit weights.
- If you touch the consistency layer, please include before/after numbers on the
  coherent vs. incoherent examples documented in `docs/RESULTS.md`.
- Format with `black` / `ruff` if available, and keep public functions typed and
  documented.

## Good first issues

See the roadmap in the README ("Known limitations and next steps"). The
structural consistency layer, in particular, is the most promising area for
contributions.
