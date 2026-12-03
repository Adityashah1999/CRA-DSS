# Changelog

Record research design and implementation changes that could affect the dissertation. For each entry, include the decision, rationale, affected dissertation section and any prior outputs that need to be regenerated.

## 0.1.0 · 2026-12-03

| Decision | Rationale and dissertation impact |
| --- | --- |
| Defined next-year occurrence on the Gleditsch and Ward state roster. Use UCDP/PRIO conflict types 2–4 and the state attribution in `gwno_loc`. | The Methods chapter should specify inclusion, interstate attribution and the treatment of continuing conflicts. |
| Pinned UCDP v26.1 for annual labels and the roster. Reserved WDI and V-Dem for structural-feature experiments, GDELT for a media-feature study, and ACLED for use within its applicable access and consent terms. | The Data chapter should document each source’s role, coverage, licence and version. Report join losses when measured. |
| Proposed one binary predictor from `t−1` for a target at `t+1`, whole-year splits and two publication buffers. | The Evaluation chapter should state the lag, held-out years and comparators. The Limitations chapter should describe the use of revised, fixed-vintage data in a retrospective design. |
| Created the Python package scaffold, dependency lists, development plan and unit tests for the target-year boundaries. | The Implementation chapter can describe the modular layout. Empirical results and performance claims await the phase 1 run. |
