# CellCheck — Part E: Object-oriented battery models

Focused reference branch derived from the verified integrated project. The complete application remains on main.

## Scope
Object-oriented battery models.
Necessary dependencies: Part A soh_percent and energy_wh; Part B health_status; Part C numerical functions; Part D load/clean for original fleet factory test.

The branch includes the original instructor Part E checks adapted for pytest collection. Other parts' tests, presentation files, and optional features are intentionally omitted. These are scoped snapshots, not independent team contributions or branches to merge wholesale into main.

## Verify
From the repository root, using Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -v
```

For the full notebook, fleet results, and presentation, use the complete main branch.
