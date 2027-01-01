# Primary Level 4 gate: not yet passed

The intended Hyperliquid archive dataset (Zenodo DOI 10.5281/zenodo.18184441) has separate historical order, trade and book-difference archives and supporting metadata. The required three archives total approximately 62.6 GB as displayed on the provider record. The reference workspace had about 18 GiB free and earlier ordinary authorised requests were denied (HTTP 403). None of these archives are used in results. The actual historical statuses, checkpoint completeness, sequence transitions and fill linkage have not been verified. A binary format parser and normalised book fixture are provided, not an exchange-tested reconstruction.

A desktop with enough free disk should use the official record and obtain files using the provider’s documented authorised acquisition method. Begin with support files; confirm sizes and checksums. Then obtain the three actual archives via the ordinary authorised route, reserving storage. Stream data; never blindly extract or treat an arbitrary day start as learned book state.

Release gates:
1. Validate binary field/status decoding on real partitions and metadata, using independent decoder and checksums.
2. Establish authoritative initial book checkpoints and sequence continuity, compare best prices and displayed quantities with independent sources, reject crossed/negative states and unresolved gaps. The normalised state helper now invalidates an invalid checkpoint or transition; its tests are not proof of historical validity.
3. Link real maker executions and cancellations to orders, quantify uncertain queue rank and censored visibility, order modifications, and partial executions; compare order and trade joins.
4. Freeze genuinely future calendar evaluation and hypotheses prior to examination; add multiple venues and meaningful regimes.
5. Evaluate realised observed-order outcomes separately from counterfactual execution. Use appropriate fee, lot, latency, market impact, funding, risk and depth assumptions, matched exposure, no-quote and simple baselines.
6. Obtain independent domain review and replication.

The current Nasdaq order lifecycle module links observed visible orders on a separate exchange and date. It does not remove any of these Hyperliquid release gates.

## Local verification of authorised downloads

The support and SOL archive requests were retried on 1 January 2027 and again received HTTP 403. The local-input verifier accepts files downloaded through the provider's normal route without making additional server requests. It compares each file with the identical version 1.0 published MD5 and records a SHA-256, byte length and official URL for later repeat checks. It does not reconstruct the order book.

From PowerShell at the repository root, with the project environment installed:

~~~powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m making.level4_gate D:\HyperliquidLevel4 --scope support
.\.venv\Scripts\python.exe -m making.level4_gate D:\HyperliquidLevel4 --scope full
~~~

Support scope expects README.md, SCHEMA.md, read_data.py and mapdir.tar.xz. Full scope also expects sol_orders_202512.tar.xz, book_diffs_202512.tar and trades_2025_12.tar. Use the user's actual destination path. Leave the archives intact and check the available space before downloading. Tests verify the offline checksum gate on deterministic inputs. The provider archives and the historical data remain outside the verified release.
