# Maturity evidence — DrugTrace (`inno-medical-drug-trace`)

**Claim: maturity level 5** — validated prototype on real public FDA shortage data with reproducible outputs.

| Level | Evidence |
|---|---|
| 2 | Need + success criteria documented in README |
| 3 | Runnable forecasting / ranking / transfer code + unit tests |
| 4 | Synthetic lab acceptance gates (`validate`) + CI |
| **5** | Public openFDA + ShortSupply evaluation → `results/results.json` + figures |

## Maturity level 5 protocol
1. Download official openFDA shortages bulk JSON (checksum recorded).
2. Download weekly ShortSupply snapshots spanning 2026-08-25 … 2026-12-15.
3. **Persistence ranking:** walk-forward logistic ridge vs age / availability / prevalence baselines at 14- and 28-day horizons among `Current` listings.
4. **Incidence forecasting:** harmonic short-horizon forecast vs moving-average baseline on weekly new package-key counts.
5. Bootstrap uncertainty on AUROC/AP and WAPE gain; write figures from the same arrays.

Reproduce: `PYTHONPATH=src python -m inno_medical_drug_trace evaluate-public`.

## Limits
See `results/results.json` → `limits`. This is not clinical deployment evidence.
