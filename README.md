# Predictive Information and Executed Value under Fill-Model Uncertainty

**Version 0.4.1 · research working paper · 1 January 2027**

A paired empirical market-microstructure study of native BBO and L2-derived quotes, directional prediction, passive execution sensitivity and activity controls. The crypto panel uses frozen public Hyperliquid data; a separate equity diagnostic uses actual order-ID-linked executions in LOBSTER samples. This is a working paper, not a peer-reviewed publication, live trading strategy or verified queue simulator.

| Primary strict-through scenario | BTC/ETH H1 | BTC/ETH H2 | SOL H2 | AVAX/XRP H2 |
|---|---:|---:|---:|---:|
| Common opportunities | 103,349 | 103,500 | 51,186 | 89,321 |
| Direction minus symmetric (bps/scheduled) | +0.3268 | +0.2413 | +0.1947 | +0.0575 |
| Equal-exposure residual (bps/scheduled) | −0.0071 | −0.0018 | +0.0017 | +0.0020 |
| Direction minus stratified control (bps/scheduled) | −0.0848 | −0.0325 | +0.0297 | −0.0015 |
| Direction net (bps/scheduled, 1.5 bps fee) | −0.4488 | −0.2752 | −0.3259 | −0.1506 |

Direction's positive touch-fill residual reverses or disappears using the displayed-size depletion proxy. Forecast-feed superiority is weaker and reference-dependent on AVAX/XRP. No claim follows that any scenario represents true fills. The study also measures how anonymous proxies disagree with 236,096 actual resting order lifecycles in three separate historical equity samples. All 12 policies and 5 scenarios are reported, including negative outcomes.

![Execution assumptions and matched exposure](figures/v4/execution.png)

## Read the work

- [Manuscript (v0.4.1)](paper/manuscript-v4.pdf)
- [Technical verification (v0.4.1)](paper/technical-verification-v4.pdf)
- [Protocol amendment](docs/publication-protocol.md)
- [Reproducibility and interpretation](docs/reproduce-v4.md)
- [Source acquisition and data terms](data/README.md)
- [Unpassed Level 4 data gate](docs/level4-roadmap.md)

## Reproduce

Python 3.12 with the pinned requirements, then:

~~~sh
python -m pip install -r requirements.txt
python scripts/reproduce_v4.py --repeat --pdf
~~~

A local TeX installation (Tectonic or latexmk/pdfLaTeX with packages) is required for PDFs. The public repository contains the executable research code, acquisition instructions, tests and aggregate results. Raw provider archives, cached data and fitted model parameters are not distributed. Model state is regenerated locally from authorised, checksum-verified source inputs and stored under ignored `data/private-fitted/`; the source manifests fix the exact input bytes. Use `--cached` if the validated files are already on disk, or `--outputs-only --pdf` to rebuild from the archived aggregate outcomes. See the reproduction guide for storage, privacy, terms and interpretation.

| Location | Purpose |
|---|---|
| src/making/publication.py | Paired forecasts, controls, five execution scenarios, date summaries |
| src/making/observed_identity.py | Actual-order linked versus anonymous measurement diagnostic |
| src/making/verify_publication.py | Independent Decimal raw CSV replay at fixed cells and aggregate checks |
| results/publication/ | Complete day-level estimates, public release hashes, test and verification receipts |
| paper/ and figures/v4/ | LaTeX source, generated tables, vector graphics and rendered papers |
| data/frozen-*-manifest.json | Source URLs, sizes and checksums |
| docs/publication-protocol.md | Timestamped retrospective design amendment and limitations |

The v0.4.1 public edition corrects the LaTeX table label and separates fitted state from research reporting. It preserves all v0.4 scientific outcomes. Earlier versions and the original full numerical receipt remain in the private archive. Five result files are byte-identical to the repeated reference run; the public summary is deterministically filtered. No new full raw-data replay is claimed for this packaging revision.

For a data-free aggregate check, set `PYTHONPATH=src` and run `python -m making.verify_publication --aggregates-only`. Full reproduction requires authorised access to the frozen source files.
