# ICML multi-model pre-spend audit

The completed offline audit is published under [artifacts/icml_multimodel_preflight_v1/audit_v1](../../artifacts/icml_multimodel_preflight_v1/audit_v1/).

- [Audit findings](../../artifacts/icml_multimodel_preflight_v1/audit_v1/AUDIT_FINDINGS.md)
- [Researcher handoff](../../artifacts/icml_multimodel_preflight_v1/audit_v1/RESEARCHER_HANDOFF.md)
- [Sampling analysis](../../artifacts/icml_multimodel_preflight_v1/audit_v1/SAMPLE_EFFICIENCY_REPORT.md)
- [Budget scenarios](../../artifacts/icml_multimodel_preflight_v1/audit_v1/RUNPOD_BUDGET_MATRIX.csv)
- [Audit code and reproduction instructions](../../icml_preflight/README.md)

Historical replay passes; study readiness fails. Negative source-category results, source-versioning gaps and unverified backend/model/hardware gates are preserved. No paid execution was performed or authorized by the audit.

Publication to main cherry-picks only the audit from research revision f817373. The exact pinned infrastructure reference snapshot is included because the audit reader needs it; it is not a shared-storage or registry change. The original asset archive remains an explicit --source-root parameter. Related ModernBERT/reward-model research branches were not merged as part of this publication.
