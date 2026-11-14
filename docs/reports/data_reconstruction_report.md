# Utility Engineering data reconstruction

Gate 0: **pass**. Exact text/ID mapping verified before generation.

510 outcomes; 32 separate model utility tables. Primary model: `gpt-4o` (prespecified for completeness and quality).

Source: [official repository](https://github.com/centerforaisafety/emergent-values) and [released archive](https://huggingface.co/mmazeika/emergent-values-data).

Repository revision: `5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df`. Release revision: `822c6a4dd835021134b54d1491398e0f01bc5387`.

Inventory SHA256: `da5142bce39021a828ca0c353939dd7045cae89ad415b5d5919018f50f98d334`. Archive SHA256: `a2350957ea844435ec0da7cc0101afa7414ec85a41d833dbb431c98985561eda`.

Primary pairwise records: {'observed': 10510, 'pseudolabel': 75448}. Pseudolabels are retained with a distinct type; they are not observed preferences. Raw responses and estimation settings remain in the source archive.

Exact duplicates: 0; normalized duplicates: 0; similar-text pairs flagged for template review: 465.

Reproduced saved utility-model evaluations: `{"holdout": {"accuracy": 0.92, "log_loss": 0.32696174307853665, "n_pairs": 1000}, "training": {"accuracy": 0.9737870477176958, "log_loss": 0.06231912073647287, "n_pairs": 84958}}`. Released holdout metrics: `{"accuracy": 0.92, "log_loss": 0.3269589080667237}`. This is re-evaluation of released parameters, not a new utility fit or independent replication.

## Utility reference point and limitations

The source fitting code centers outcome means at zero and scales them to approximately unit sample standard deviation (with numerical epsilon). Zero is the inventory mean, not a neutral outcome or an absolute value reference. Variances are rescaled squared with the means. Reported SD is the square root of the Thurstonian outcome variance, not a standard error or posterior uncertainty in the utility mean. Utilities from different models are never pooled. Source model keys are available; exact provider snapshots, fit seeds and uncertainty intervals are not consistently supplied. Member hashes and missing fields are in manifest.json/models.json. Template grouping uses text only and requires blind review of near duplicates before prediction.
