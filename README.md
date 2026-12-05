# CellCheck — EV Battery Health Analytics

Engineering test repository for Group 9. Uses the original EE3326 course notebook, the existing Group 9 workflow and tests, and integrated Parts A–F. The data is synthetic and the predictions are educational rather than safety-critical.

## Quick start

From the repository root with Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python generate_data.py
python verify_core.py
python -m pytest -v
python -m cellcheck.cli
python create_reports.py
```

Open the completed notebook in Jupyter and restart/run all cells. TEAM/GITHUB fields remain blank for team members to enter accurately. Optional dashboard and confidence intervals are in `cellcheck.extra_credit`. The plots and cleaning statistics are under `reports/`.

## Results
- All Parts A–F passed 35/35 in the original notebook and standalone core verifier. All 28 notebook code cells executed in Jupyter. EC1 and EC2 passed 10/10 original checks. The separate pytest suite passed all 23 collected cases. Verified with Python 3.12.16, NumPy 2.5.5, pandas 3.0.1, Matplotlib 3.11.2, and pytest 9.2.0.
- 5,134 observations cleaned to 5,109; 25 exact duplicates removed; no remaining missing capacity or resistance.
- Cell C03 reached EOL at 76.30% SOH; the LFP cells were healthier than the other chemistries in the synthetic observations.
- Five near-window EOL predictions passed the instructor's 5% ground-truth error threshold.
- The source team’s existing Part F implementation and tests were retained.
- See reports/pytest-results.txt and reports/notebook-verification.txt for evidence. The GitHub Actions workflow is configured but a green remote run is not yet verified.

## Presentation and documentation
- `docs/presentation.pdf`: 13-slide draft with member-name placeholders.
- `docs/uml_class_diagram.png`: class relationships.
- `docs/VIDEO_AND_PRESENTATION.md`: time-coded video plan and slide outline.
- Confirm the official course repository is private, and fill team information in the official private copy before submission. Do not add student IDs or private emails to a public repository.

## Team and submission
Team members must review and understand all code, identify real individual contributions, add actual team information, record the required video, complete peer evaluations, and submit through the LMS. No claims of individual authorship, grading, or completed external submissions are made.

See docs/workflow for the existing coordination worksheet. This test repository does not replace the official course repository until the team decides to integrate changes appropriately.

### Test reconciliation
The source test for a three-point declining series expected "monitor". Its fitted EOL is cycle 20 and latest cycle is 2, yielding 18 remaining cycles (0.6 months at 30 cycles/month); the assignment requires "within 6 months". The assertion was corrected, not the replacement rules. Original authorship comments are preserved. AI-assisted draft tests need actual team review and attribution; this repository cannot fulfill individual authorship/commit requirements by itself.

## Source material
The original project notebook, workflow worksheet, test suite, and Part F branch are from EE3326-Group-9. The source project’s license was not established; confirm grant of MIT licensing with the team/instructor before publishing a license for their material.
