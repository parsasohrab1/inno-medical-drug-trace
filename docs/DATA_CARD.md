# Data card — DrugTrace public validation

## Primary: openFDA Drug Shortages
- **URL:** https://download.open.fda.gov/drug/shortages/drug-shortages-0001-of-0001.json.zip
- **Docs:** https://open.fda.gov/apis/drug/drugshortages/
- **Licence:** CC0 1.0 / U.S. Government work (https://open.fda.gov/license/)
- **Provenance file:** `data/raw/openfda/SOURCE.json` (sha256, record count, download date)
- **Unit of observation:** product/presentation/company shortage listing (not a patient)

## Secondary / temporal archive: ShortSupply
- **URL:** https://github.com/MrMushu/shortsupply
- **Role:** weekly point-in-time snapshots for persistence labels and new-key incidence diffs
- **Licence note:** underlying FDA feed CC0; ShortSupply archive layer CC BY 4.0
- **Provenance file:** `data/raw/shortsupply/SOURCE.json`

## Synthetic sample (lab only)
- `data/sample/*.csv` from `generate` — not used for maturity level 5 claims.

## Privacy
No patient, encounter, or hospital inventory data. Public regulatory listings only.
