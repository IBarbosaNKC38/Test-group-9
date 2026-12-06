# CellCheck — Part F: Fleet reporting and CLI integration

Focused reference branch derived from the verified integrated project. The complete application remains on main.

## Scope
Fleet reporting and CLI integration.
Necessary dependencies: Parts A/B health helpers, C numerical predictions, D load/clean and E object models.

The branch includes the original instructor Part F checks adapted for pytest collection. Other parts' tests, presentation files, and optional features are intentionally omitted. These are scoped snapshots, not independent team contributions or branches to merge wholesale into main.

## Verify
From the repository root, using Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -v
```

For the full notebook, fleet results, and presentation, use the complete main branch.
