# CellCheck — Part D: Pandas data pipeline

Focused reference branch derived from the verified integrated project. The complete application remains on main.

## Scope
Pandas data pipeline.
Necessary dependencies: Part A soh_percent and Part B health_status; instructor dataset generator.

The branch includes the original instructor Part D checks adapted for pytest collection. Other parts' tests, presentation files, and optional features are intentionally omitted. These are scoped snapshots, not independent team contributions or branches to merge wholesale into main.

## Verify
From the repository root, using Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -v
```

For the full notebook, fleet results, and presentation, use the complete main branch.
