# Capstone report, college format

This folder is the End-Semester capstone report in the format the college
sent (TIET, Computer Science and Engineering Department). The research-paper
draft in `report/` is a different document and is kept as it is.

## Guidelines it follows

The college's files are in
`C:\Users\ACER\Desktop\Capstone\Final eval\Guidelines from college\`.

| Guideline (Report Format Guidelines) | Where it is set |
|---|---|
| A4 portrait, single side | `main.tex`, document class and `geometry` |
| Margins 1" top, bottom, right; 1.5" left | `geometry` |
| Times New Roman, 12 pt | `mathptmx`, 12 pt class |
| Chapter names 16 pt bold, headings 14 pt bold | `\titleformat` in `main.tex` |
| Line spacing 1.5 | `\onehalfspacing` |
| Page number bottom centre | `\pagestyle{plain}` |
| Table content 10 pt | `\tabfont` at the start of every table |
| Table and figure captions 10 pt | `\captionsetup` |
| References numbered `[n]`, single spaced | IEEEtran style inside `singlespace`, `backmatter.tex` |

The chapter and section structure is the one in `Capstone File End Sem.pdf`
(cover page, abstract, declaration, acknowledgement, contents, lists,
chapters 1 to 7, Appendix A references, Appendix B plagiarism report, SDG
mapping). The template skips section 2.2 (2.1 is followed by 2.3); the report
keeps that numbering on purpose.

## Files

| File | Content |
|---|---|
| `main.tex` | Layout and the block "Project and team details" |
| `frontmatter.tex` | Cover, abstract, declaration, acknowledgement, contents, lists, abbreviations |
| `chapters/ch1_introduction.tex` | Chapter 1 |
| `chapters/ch2_requirements.tex` | Chapter 2: literature survey table, SRS, cost, risk |
| `chapters/ch3_methodology.tex` | Chapter 3 |
| `chapters/ch4_design.tex` | Chapter 4: architecture and design diagrams |
| `chapters/ch5_implementation.tex` | Chapter 5, sections 5.1 to 5.4 |
| `chapters/ch5_results.tex` | Chapter 5, sections 5.5 to 5.7 |
| `chapters/ch6_conclusions.tex` | Chapter 6 |
| `chapters/ch7_metrics.tex` | Chapter 7: peer matrix, roles, schedule, SO mapping |
| `backmatter.tex` | References, plagiarism report page, SDG mapping |
| `references.bib` | 35 entries, written from memory: check each one |
| `figures/` | College logo, two demo screenshots, two output frames |

## Building

No LaTeX is installed on the project laptop. Upload
`capstone_report_overleaf.zip` (in the repository root) to Overleaf: New
Project, Upload Project. Main file `main.tex`, compiler pdfLaTeX. The source
was checked statically only (braces, environments, cross-references,
citations, table columns), so expect to fix a few errors on the first
compile.

## What the team must fill in

1. `main.tex`, block "Project and team details": registered project title,
   CPG number, roll numbers and names, mentor, co-mentor, department head,
   semester.
2. Every `\todo{...}` in the source (they print in red). Search the project
   for `\todo`. At the time of writing:
   * objectives: confirm they match the ones the mentor and panel approved;
   * cost analysis: indicative prices, if the panel wants them;
   * official test run and its numbers (Sections 5.1 and 5.5.8);
   * the three quoted rows of the state-of-the-art table: check against the
     papers;
   * frame rate of the Phase II system (needs an idle machine);
   * two more screenshots (menu, deployment table);
   * course codes of the relevant subjects;
   * peer assessment matrix; roles and schedule dates;
   * the analytical-assessment questions: check against the department's
     list;
   * the plagiarism report.
3. Signatures on the declaration and acknowledgement pages.

## Where the numbers come from

| Table or figure | Source |
|---|---|
| Phase I tables (steps, matching, modes, test) and the first tau figure | `RESULTS_SUMMARY.md`; same numbers as the paper draft in `report/` |
| Official splits, data counts | `project_log.md`, entries of 2026-11-12 |
| Evaluator checks | `outputs/official/uavdt_toolkit_baselines.md`, `outputs/official/crosscheck_*.json` |
| Detector and input size | `outputs/official/night1_detector_val_*.json`, `night2_detector960_val.json` |
| Threshold sweep | `outputs/official/sweep_night3/sweep.md` and `sweep_night2_det960/` |
| Phase II validation results, ablations, tau | `outputs/official/ablations_det960/` (`components.md`, `appearance.md`, `tau.md`) |
| Deployment tables and figures | `RESULTS_SUMMARY.md` (Phase I networks) |
| Test counts | `python -m unittest discover -s tests` (339) |
