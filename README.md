# inno-medical-drug-trace (DrugTrace)

**Drug demand & shortage risk analytics** — short-horizon **FDA drug-shortage persistence ranking** and therapeutic-category **incidence forecasting** on public open data.

> Status: **maturity level 5** — validated prototype on **real public FDA/openFDA shortage timelines** (plus ShortSupply snapshot archive). Not a clinical, inventory, or procurement deployment.

## Need
Manufacturers and health-system pharmacy teams need early, auditable signals of which active shortage listings are likely to **persist** over the next weeks, and how **new shortage presentations** are evolving by therapeutic category — without claiming closed-loop ordering or patient-level demand prediction.

## Product
- Persistence **risk ranking** for currently listed shortage presentations (14- and 28-day horizons)
- Weekly **incidence** series of newly appearing shortage package keys (ShortSupply diffs)
- Lab helpers for synthetic demand/expiry/transfer demos (regression only)

## Maturity level 5 evidence

| Item | Location |
|---|---|
| Public datasets + licence + checksums | `data/raw/openfda/SOURCE.json`, `data/raw/shortsupply/SOURCE.json` |
| One-command evaluation | `python -m inno_medical_drug_trace evaluate-public` |
| Metrics JSON | `results/results.json` |
| Narrative summary | `results/RESULTS.md` |
| Figures from the same run | `figures/fig1_*.png` … `fig4_*.png` |
| Limits (honest) | listed in `results/results.json` → `limits` |

### Reproduce
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m inno_medical_drug_trace evaluate-public
python -m unittest discover -s tests -v
```

The evaluate command downloads openFDA bulk JSON (if missing) and weekly ShortSupply snapshots (if missing), then writes `results/` and `figures/`.

### Datasets
1. **openFDA Drug Shortages** bulk zip — U.S. Government / CC0 ([terms](https://open.fda.gov/license/), [endpoint docs](https://open.fda.gov/apis/drug/drugshortages/)).
2. **ShortSupply** weekly snapshots of the same feed — archive layer CC BY 4.0; underlying FDA data CC0 ([repo](https://github.com/MrMushu/shortsupply)).

### What is *not* claimed
- No hospital inventory telemetry, no patient demand, no clinical decision support clearance.
- No plant/pharmacy deployment, no closed-loop procurement, no shortage prevention guarantee.
- openFDA monthly incidence reconstructed from the live feed is **survivor-biased** (resolved rows are purged); primary incidence evidence uses ShortSupply snapshot diffs.

## Lab / synthetic regression (not maturity level 5)
```bash
python -m inno_medical_drug_trace generate --out data/sample
python -m inno_medical_drug_trace validate
python -m inno_medical_drug_trace demo
```

## Users
Health-system pharmacy analytics, formulary/operations research, public-health informatics researchers studying shortage lists.

## Notes
Part of the `inno-medical-*` product line. Outputs are research/decision-support prototypes only.
