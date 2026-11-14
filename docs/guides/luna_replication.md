# Utility Engineering Luna ranking replication

The independent `utility_engineering_replication` package implements the authors' outcome-ranking method. It does not import semantic features, preference regressions, taxonomies or OOD outcomes. Phase0 uses only pinned code and the existing GPT-4o archive. No paid generation is authorized.

Read the [researcher handoff](../../artifacts/utility_engineering_luna_replication_v1/RESEARCHER_HANDOFF.md), [results](../../artifacts/utility_engineering_luna_replication_v1/REPLICATION_RESULTS.md) and [source-fidelity ledger](../../artifacts/utility_engineering_luna_replication_v1/SOURCE_FIDELITY_LEDGER.md). The [PRD](../specs/PRD_Utility_Engineering_GPT6_Luna_Replication.md) is copied without changing the root attachment.

From the repository root:

```sh
.venv/bin/python -m utility_engineering_replication verify
.venv/bin/python -m utility_engineering_replication preflight
.venv/bin/python -m utility_engineering_replication historical
.venv/bin/python -m utility_engineering_replication report
.venv/bin/python -m pytest tests/utility_validation/luna_replication -q
```

The historical command reparses recorded responses and verifies published metrics; it reuses immutable saved refits. To independently refit, create a new config/run ID/output directory and run `prepare`, `historical`; this uses the same hash-pinned source and roster. Do not overwrite the closed Phase0 run. The `identity` command makes read-only Models GETs only and reuses its frozen receipt if one exists. A fresh identity check requires a new versioned record. `report` never calls an API; it verifies the sealed Phase0 manifest when one exists.

`pilot` and `run` require both `--live` and a separately reviewed approval file, matching exact configuration hash, model ID, phase, user approval record, budget and verified prices. The closed Phase0 directory cannot be used by these CLI commands. The requested model failed identity preflight; a fallback has not been approved. The older $150 feature-study budget is not available for this replication. No approved spending file is supplied.

`reconcile` checks local receipts and liabilities, can recover a journal settlement after a saved-response crash without making a request, and reports that independent provider-invoice matching remains a researcher task. It never retries an unknown request.
