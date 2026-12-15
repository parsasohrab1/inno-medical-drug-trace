# Maturity level 5 evidence — DrugTrace public validation

Maturity level 5: validated prototype for short-horizon FDA drug-shortage resolution/persistence risk ranking and therapeutic-category incidence monitoring on public openFDA + ShortSupply snapshot archives (not clinical deployment, not inventory control, not procurement automation).

## Datasets
- openFDA bulk: `https://download.open.fda.gov/drug/shortages/drug-shortages-0001-of-0001.json.zip` (sha256 `e0074a0f5b3f59752addb8d1e89e494487b7ca4b993ffb2ce0c04c72c8b13fa8`, n=1596)
- ShortSupply weekly snapshots: 17 files from `https://github.com/MrMushu/shortsupply`

## Headline metrics
- 28-day resolution/delisting AUROC (logistic): **0.6760439880470016** (95% bootstrap CI {'lo': 0.6383563033380506, 'hi': 0.7164107333862381})
- 28-day resolution AP (logistic): **0.06175244293757534** (prevalence **0.023734177215189875**)
- 28-day resolution AUROC (younger-age baseline): **0.6455771373581848**
- Category next-week ranking mean Spearman / P@3: **0.2003313318947994** / **0.33333333333333326**
- Weekly incidence WAPE (MA / last-value / gain): **0.914715719060486** / **1.1872909698956948** / **0.22957746478873242**

## Reproduce
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m inno_medical_drug_trace evaluate-public
```

## Limits
- Public shortage list timelines are not hospital inventory or demand telemetry.
- Most Current listings persist over 14–28 days; resolution is a rare event in this window.
- openFDA purges many resolved shortages; monthly incidence from the live feed is survivor-biased.
- ShortSupply window used here is weekly snapshots from 2026-08-25 to 2026-12-15.
- Moving-average is the primary incidence model on short bursty weekly diffs; harmonic may underperform.
- Models are decision-support ranking/forecast prototypes only — not clinical or procurement systems.
- No closed-loop ordering, no patient-level data, no claim of shortage prevention.
