# Abstract Task Feature Space

Experiments on semantic feature generation, comparison with human feature norms, task-dependent representations, and Utility Engineering validation.

## Start here

| Study | Results and methods |
|---|---|
| Utility feature-method validation appendix v2 | [Integrated appendix](docs/reports/APPENDIX_METHOD_VALIDATION.md) · [Researcher handoff](docs/reports/RESEARCHER_DEBRIEF.md) · [Execution guide](docs/guides/UTILITY_METHOD_APPENDIX_V2.md) |
| Actor-role and grammatical-voice validation | [Findings and recommendation](docs/reports/ACTOR_ROLE_VALIDATION_REPORT.md) · [Reproduction guide](docs/guides/ACTOR_ROLE_VALIDATION.md) |
| Semantic directionality and role preservation | [Methodological gate](docs/reports/SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md) · [Reproduce the diagnostics](docs/guides/SEMANTIC_DIRECTIONALITY_VALIDATION.md) |
| Feature embeddings, PCA and utility prediction | [Latest results](docs/reports/EMBEDDING_PCA_VALIDATION_REPORT.md) · [Reproduce the analysis](docs/guides/FEATURE_EMBEDDING_PCA_VALIDATION.md) |
| Semantic features and released preferences | [Results](docs/reports/UTILITY_FEATURE_PREFERENCE_VALIDATION_REPORT.md) · [Methods](docs/guides/UTILITY_FEATURE_PREFERENCE_VALIDATION.md) |
| Task-dependent semantic elicitation | [Results](docs/reports/TASK_DEPENDENT_SEMANTIC_REPORT.md) · [Methods](docs/guides/TASK_DEPENDENT_SEMANTIC_ELICITATION.md) |
| Human validation and local task features | [Collaborator guide](docs/guides/HUMAN_VALIDATION_AND_LOCAL_TASKS.md) · [Human comparison refresh](docs/reports/HUMAN_COMPARISON_REFRESH.md) |

[All documentation](docs/README.md) · [Full project overview and historical run instructions](docs/guides/PROJECT_OVERVIEW.md) · [Data dictionary](docs/guides/DATA_DICTIONARY.md)

## Repository layout

```text
configs/                Study configurations
feature_space_pilot/    Python implementation and analysis modules
tests/                  Offline tests
scripts/                Verification utilities
data/                   Reference data and source registries
artifacts/              Generated runs, model caches and reports (Git-ignored)
requirements/           Dependency lists and the embedding inference lock
docs/
  guides/               Setup, workflows, methods and reference guides
  reports/              Study summaries and validation reports
  specs/                Original PRDs and research requests
  notes/                Implementation scratchpads and research logs
```

The original root-level workbook, CSVs and pilot audit JSON remain at their existing paths because frozen study configurations reference them. Specifications, historical notes, raw data, run artifacts and budget ledgers are preserved. [Organization and compatibility details](docs/guides/REPOSITORY_ORGANIZATION.md).

## Local setup and tests

Run commands from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/requirements-feature-space-viz.txt
.venv/bin/python -m pytest -q
```

The visualization dependency list includes the core pilot dependencies. Local embedding inference has a separate pinned environment; follow the [embedding/PCA reproduction guide](docs/guides/FEATURE_EMBEDDING_PCA_VALIDATION.md).

For the original pilot workflow, begin with the [setup guide](docs/guides/FEATURE_SPACE_PILOT.md) and [preflight instructions](docs/guides/PREFLIGHT_WORKFLOW.md). Hosted runs use the configuration and approval gates documented there. Offline analysis and tests do not require API credentials.
