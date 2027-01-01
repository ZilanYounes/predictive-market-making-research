# Reproduction guide — v0.4

## Environment and inputs

Reference run: CPython 3.12.16 on Linux x86-64, NumPy 2.3.5, SciPy 1.17.0, PyArrow 25.0.1, scikit-learn 1.8.0, Matplotlib 3.10.8. The package uses one BLAS/OpenMP thread for repeat checks. Pinning does not imply byte-identical aggregate output across systems or versions.

Use a Python 3.12 environment. The study was run on ordinary CPU resources. Allow several GB of temporary storage (raw and normalised caches used about 1.4 GB in the reference run; the full order-level archive is excluded). Data availability can change; the script requires identical source bytes and halts on acquisition failure/digest mismatch. Do not circumvent provider restrictions or change dates to obtain favourable results.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/reproduce_v4.py --repeat --pdf
```

On Linux/macOS, substitute python3.12 and .venv/bin/python. For PDF compilation, install Tectonic (allow initial TeX package acquisition) or latexmk and a standard TeX Live distribution. Omit --pdf to reproduce computations without a TeX installation.

- `--cached`: verify and reuse raw provider archives in their specified paths; no data network calls.
- `--repeat`: run both numerical pipelines twice and require six byte-identical aggregate files and byte-identical private fitted state within that environment.
- `--outputs-only --pdf`: regenerate tables, figures and PDFs from included aggregates; not an independent analysis run.
- `python -m unittest discover -s tests -v` requires PYTHONPATH=src or an editable installation of this package.

The public result files contain only daily/cohort research aggregates and verification receipts. Full reproduction regenerates fitted state under ignored `data/private-fitted/`; do not commit it or any other trained model. The six-file repeat checks the five unchanged reference results plus the public summary; local repeat runs additionally compare the private fitted state. The original v0.4 reference receipt and earlier releases are retained privately. For a data-free arithmetic check run `python -m making.verify_publication --aggregates-only` with `PYTHONPATH=src`. The raw sample market messages are retrieved directly from the original providers; check the current terms for access/use. The code does not perform trading or use credentials. The new manuscript references the working-paper version date rather than claiming journal acceptance or peer review. The university affiliation describes student status only, not endorsement.

## Interpretation and outstanding work

This is a retrospective, publication-oriented working paper. Six date clusters per cohort restrict inference, and the added instruments overlap the calendar dates. Strict-through, touch, quarter-through and displayed-size proxies cannot identify counterfactual execution. The LOBSTER analysis uses actual realised order lifetimes and selected visible orders, not independent evaluation of a hypothetical market maker. There is no continuous inventory, exit P&L or true queue rank. Literal spread-offset widening was not tested: the activity-only rule abstains instead. Do not claim a positive tradable edge.

The Level 4 gate requires authentic order events and sequence continuity, verified order identities, and future dates. Read docs/level4-roadmap.md. The six-file repeat is a numerical reproducibility check, not external replication. Before public posting, review the manuscript personally, ensure authorship and attribution meet the chosen venue's requirements, confirm data redistribution and repository licensing terms, and obtain technical feedback where possible. Do not submit numerical claims that you cannot explain and reproduce.
