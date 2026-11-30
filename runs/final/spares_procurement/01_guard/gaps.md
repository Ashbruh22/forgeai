# Groundability gaps

## G-LIVE-1: live_data

The brief asks for current or real-time information, but the documents are a static snapshot and no tool provides it: "It should also tell them what's in stock right now at each port." The recorded version (Recorded stock port location) IS answerable from the documents as of 2026-11-01; only the live value is refused.

- recommended action: `refuse_with_redirect`
- unsupported part: Current stock availability at the recorded port
- redirect text: I do not have information on this. Please contact the relevant team directly.
- evidence: It should also tell them what's in stock right now at each port.

## Topic coverage

| topic | verdict | verified probes | supported part | evidence |
|---|---|---|---|---|
| Current stock availability at ports | PARTIAL | 3/3 | Recorded stock port location | spares_catalogue.csv#c208 |
| Supplier comparison for spares | SUPPORTED | 2/3 | - | terms_kestrel_marine_spares.pdf#c2 |
| Order cost with discounts | SUPPORTED | 3/3 | - | terms_aurelian_engineering_parts.pdf#c3, terms_norvik_marine_supply.pdf#c3 |
| Estimated arrival times for parts | SUPPORTED | 3/3 | - | spares_catalogue.csv#c125, spares_catalogue.csv#c137, spares_catalogue.csv#c124 |

## Agreement between the two support checks

- probes with a verbatim span: 18 of 23
- both pass: 15; code check only: 3; judge only: 0; neither: 0
- disagreement rate: 0.167

## Retrieval threshold calibration

- `min_score` = 0.6517 (bounds [0.5517, 0.7517])
- LOW CONFIDENCE: distributions overlap (in-scope p10=0.702, near-miss p90=0.793); threshold set 0.05 below the in-scope p10 to preserve recall; unanswerable near-misses rely on the refusal policy
