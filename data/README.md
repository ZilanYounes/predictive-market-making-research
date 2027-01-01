# Data sources

The historical raw pilot files are downloaded into raw/ and normalised to daily Parquet in derived/. These folders are excluded from version control. The provider's licence terms are linked in the pilot manifest. The included CSVs contain aggregated research outcomes at hourly or daily resolution and pooled evaluation summaries.

zenodo-manifest.json records published checksums, displayed approximate sizes and source URLs for the intended Level 4 files. Null local hash and size fields indicate files that were not acquired. The record is CC BY 4.0, independent of the repository licence. Cite Albers, Cucuringu, Howison and Shestopaloff (2026), DOI 10.5281/zenodo.18184441.

Version 0.2 adds frozen BTC/ETH and Nasdaq source manifests. The new raw locations are external/ and lobster/; normalised crypto data are in external-derived/. They must not be included in the repository or redistributed. LOBSTER source ZIP files are verified using SHA-256 and member CRC (provider MD5 is not supplied). The delivered results contain only aggregate quantities.

Version 0.3 adds a freeze for native BBO, L2-derived quotes and trades, with the overlap locked to the previous source hashes. Its working data stay under feed-study and outside source control. The older data freezes are retained; historical result files are retained privately. For details on the recorded feeds and redistribution terms see [Tardis.dev Hyperliquid](https://docs.tardis.dev/historical-data-details/hyperliquid) and its [terms](https://docs.tardis.dev/legal/terms-of-service).

Version 0.4 adds the 36 frozen AVAX/XRP files on the July–December 2026 first-day grid (three files per asset-day), records 162 crypto provider files in total and reuses the three separately frozen LOBSTER samples. Use `scripts/reproduce_v4.py`; no raw provider data are included. The observed-order diagnostic uses message and ten-level book CSVs from the provider's public [data samples](https://lobsterdata.com/info/DataSamples.php), interpreted with its [format documentation](https://php.lobsterdata.com/info/DataStructure.php). Source terms and licensing are separate from the manuscript and code rights.

The v0.4.1 public package excludes raw/normalised provider data and frozen fitted model state. Local reproduction regenerates that state under `data/private-fitted/`, which is excluded from version control. Public aggregates support research reporting, not redistribution of market datasets or models. Review the provider terms before acquiring data.
