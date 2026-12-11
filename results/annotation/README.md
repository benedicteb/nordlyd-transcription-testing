# Blinded error annotation

Copy `to_annotate.csv` to `annotator_A.csv` and `annotator_B.csv`; two people label each row independently without looking at `key.csv` (which maps codes to systems). Listen to the audio (data/<audio>) when in doubt. A row can have several errors: list every category that applies, separated by ';' (the first one counts for kappa).

category: recognition_error | valid_variant | number_or_abbreviation_format | disfluency | reference_error | other

Then: `uv run python -m bench.analyze --kappa results/annotation/annotator_A.csv results/annotation/annotator_B.csv` (Cohen's kappa + categories per system, on agreed rows).
