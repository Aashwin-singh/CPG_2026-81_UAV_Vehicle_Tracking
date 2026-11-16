# Capstone report (LaTeX)

Research-paper format, IEEE conference layout. First full draft written
2026-11-11.

## Files

| File | Content |
|---|---|
| `main.tex` | document class, packages, title, authors; pulls in the sections |
| `sections/abstract.tex` | abstract and keywords |
| `sections/introduction.tex` | I. Introduction |
| `sections/related_work.tex` | II. Related Work |
| `sections/method.tex` | III. The Tracker |
| `sections/deployment.tex` | IV. Edge-Ground Deployment |
| `sections/experiments.tex` | V. Experimental Setup |
| `sections/results.tex` | VI. Results |
| `sections/discussion.tex` | VII. Discussion and Conclusion |
| `references.bib` | bibliography (35 entries) |
| `figures/` | the two output frames; all other figures are drawn in LaTeX |

## Build on Overleaf

1. Overleaf, New Project, Upload Project, choose `report_overleaf.zip` (in
   the repository root).
2. Menu, Compiler: pdfLaTeX. Main document: `main.tex`.
3. Recompile.

The draft has **not been compiled yet** (no LaTeX on the project laptop). It
passed automatic checks for balanced braces and environments, defined
references and citation keys, and table column counts. If Overleaf reports an
error, note the file and line number.

## To do before submission

- [ ] Replace the author block in `main.tex` (names, department, institution,
      mentor).
- [ ] Check every entry in `references.bib` against the publisher's page.
- [ ] Read every number against `RESULTS_SUMMARY.md`.
- [ ] Add sections the college template requires (acknowledgment, etc.).
- [ ] If the college needs a single-column report, change the document class
      in `main.tex`; the section files do not need to change, but the wide
      test table (`table*`) and figure widths should be checked.

## Where each number comes from

| In the report | Source |
|---|---|
| Table II (step-by-step) | `RESULTS_SUMMARY.md` section 3.2 and 6e |
| Table III (matching) | `RESULTS_SUMMARY.md` section 4 |
| Identity-switch analysis | `RESULTS_SUMMARY.md` section 4.2 |
| Table IV and Fig. 3 (tracking-frame modes, tau) | `project_log.md`, entry of 2026-11-08 |
| Table V (test and comparison) | `RESULTS_SUMMARY.md` sections 1 and 2 |
| Table VI (placement, network) | `RESULTS_SUMMARY.md` section 6b, full sweep |
| Table VII (FEC) | `RESULTS_SUMMARY.md` section 6c |
| Table VIII and Fig. 5 (asynchronous) | `project_log.md`, entry of 2026-11-09 |
| Fig. 4 (output frames) | `scripts/demo.py` on the two demo clips, final configuration |
