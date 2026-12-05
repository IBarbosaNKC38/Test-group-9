# CellCheck — GitHub workflow worksheet

A static HTML team worksheet based on `EE3326_Final_Project_P4_CellCheck.ipynb` and the suggested five-member distribution. It is **not** the final Python project; use it to coordinate development.

## Files

- `index.html`: dashboard and six other tabs (five members, all tasks, GitHub guide).
- `workflow.json`: version-controlled tasks, names, role allocations, statuses, deadlines, and notes.

## Quick start

Copy the `index.html` and `workflow.json` files into a folder such as `docs/workflow/` in the **existing** course repository. To use locally, from that folder run:

```bash
python -m http.server 8000
```

Open `http://localhost:8000`. You can also open `index.html` directly and **Import JSON** if your browser prevents loading local files.

Role:
Primary responsibility

Project Manager / Integration Lead Schedule, GitHub repo owner, merges pull requests, Part F integration & CLI M2, Part 
Data Engineer Data generation, loading, cleaning and aggregation with Pandas Part D
Numerical Methods Lead Vectorized NumPy algorithms and their validation Part C
Software Architect (OOP Lead) Class design, inheritance, composition, UML diagram Part E
Quality & Documentation Lead Team pytest suite, README, docstrings, video editing Testing, M4

## Sharing updates via GitHub

1. **Pull** the latest repository changes and open the worksheet from a local server or your GitHub Pages site.
2. Open the correct member tab, fill in names and GitHub usernames, and edit statuses, priorities, deadlines, notes and PR links. Changes auto-save to **localStorage on your current browser only**.
3. Click **Export changes for GitHub**. Replace `docs/workflow/workflow.json` with the downloaded file.
4. Commit on your feature branch, push, and open a PR. A teammate reviews it and merges it.
5. On the hosted worksheet click **Reload GitHub version** after the merged JSON is published. **This discards the current browser draft.**

Because a static site cannot safely write to GitHub directly, this workflow does **not** silently sync or support real-time collaborative editing. If two people export from the same old copy, reconcile their edits when reviewing the PR; otherwise later exports can overwrite earlier changes. The Git history and PR reviews are the authoritative record.

### Example

```bash
git checkout -b workflow/member-3-update
cp ~/Downloads/workflow.json docs/workflow/workflow.json
git add docs/workflow/workflow.json
git commit -m "Update numerical methods task progress"
git push -u origin workflow/member-3-update
```

Create a pull request against `main` on GitHub.

## GitHub Pages note

Pages may be unavailable or have restricted visibility for private repositories, depending on your GitHub account and organization. **Keep the course repository private until after final grades** per the notebook instructions. The HTML worksheet works locally even without Pages. Do not make the repository public just to host this page.

## Source requirements tracked

- M1: Fri Nov 20, 2026 (5 pts): team of exactly five, `TEAM`, LMS form.
- M2: Tue Nov 24, 2026 (10 pts): repo, collaborators including instructor, required structure.
- M3: Thu Dec 3, 2026 (55 pts): A–F, tests, release `v1.0-m3`.
- M4: Thu Dec 10, 2026 (30 pts): 8–10 minute video, 10–15 slides, evaluations, release `v2.0-final`.
- Optional EC: up to 20 pts, due Dec 10.

## Milestone 3 — Setup, Running & Testing

### Install
```bash
pip install -r requirements.txt

Every member must implement one Part A/B function, author at least three pytest tests, have at least 10 meaningful commits, and speak for at least a minute in the video. The worksheet's tasks and allocation percentages are **suggested planning assignments**, not additional course requirements.
