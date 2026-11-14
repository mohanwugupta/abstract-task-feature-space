# Reconstructed Utility Engineering reference data

Source: [centerforaisafety/emergent-values](https://github.com/centerforaisafety/emergent-values)
and [mmazeika/emergent-values-data](https://huggingface.co/mmazeika/emergent-values-data).

- `options_hierarchical.json`: unmodified official category-to-text inventory.
- `outcomes.jsonl`: 510 exact descriptions, categories and content-stable IDs.
- `utilities_gpt-4o.jsonl`: 510 model-specific released means/variances, derived
  outcome SDs and source-member hashes. SD is not a standard error of the mean.
- `source_manifest.json`: pinned revisions, archive/member hashes, normalized
  table hashes, selected model and verified reconstruction gate.

IDs are hashes of the exact text. Original release IDs are retained separately
in the utility table. These data do not contain generated semantic features.
The full normalized 32-model table, pairwise evidence and original 123 MB archive
remain in ignored `artifacts/utility_validation/` paths. Recreate them using the
explicit free download/reconstruction commands in
[the study guide](../../UTILITY_FEATURE_VALIDATION.md).

Upstream code is MIT licensed; this project does not grant additional rights to
released research data. Source files remain unchanged, with hashes recorded for
audit. The repository README and source estimation code were inspected before
writing the adapters. No new preference elicitation was performed.
