# Repository organization

Documentation lives under `docs/`: guides describe workflows and methods, reports summarize results, specs preserve original research requests, and notes retain implementation scratchpads. The previous full root README is retained as [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md). The [documentation index](../README.md) lists every document.

Dependency lists are grouped under `requirements/`. Their filenames and contents are preserved, including the visualization list's relative include of the core pilot list. Run shell examples from the repository root; Markdown links are relative to their containing document. CI uses the new dependency location.

Study inputs, configurations, generated artifacts, model caches, source receipts and budget ledgers retain their existing paths. In particular, the root workbook/CSVs remain available to historical human-study configurations. No experiment is rerun or paid request submitted by the organization change.

## Frozen source compatibility

Some completed experiments hash PRDs at their former root paths. Those specifications were moved byte-for-byte. [path_migrations.json](../path_migrations.json) records every old/new location and before/after checksums. Original specifications, scratchpads and dependency files retain their exact bytes; current guide/report links are rebased to their new locations.

The shared `file_hash` reader resolves explicitly recorded old paths to the relocated files when the old path is absent. Existing files always take precedence. Unknown paths still fail normally; paths outside the repository do not inherit aliases, and destinations cannot escape the repository. This compatibility applies to fingerprint reads only, not file writes or shell commands. Frozen manifests and their logical source identifiers remain unchanged.

Three regression tests were added before implementation: relocated hashes, existing-file precedence/missing paths, and repository boundaries. They failed before the compatibility helper existed and passed afterward. The utility/PCA source and semantic-seal checks are also rerun after the move. Existing immutable artifacts are verified rather than edited to change their historical wording or links.

## Verification after organization

All **428 tests pass**, including the three relocation regressions. Every local documentation link and dependency include resolves. All 42 moved files are accounted for in the migration manifest, and all 14 specifications/notes/dependency files designated byte-preserved retain their original checksums.

The six cached embedding/PCA stages (`audit`, `embed`, `interpret --seal`, `predict`, `preferences`, `report`) complete offline without changing any cached artifact bytes. All 129 frozen input hashes, three budget ledgers and the original semantic seal still verify. No paid calls were made.
