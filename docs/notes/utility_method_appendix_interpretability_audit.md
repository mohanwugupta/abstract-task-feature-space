# Fixed-sample interpretation audit

This is an AI-assisted inspection, not human annotation. The six outcome IDs were selected by hashed ID before new D60 utility fitting; see `audit/central_ancillary_sample.json`. The original wording and all sentence weights remain in the inventory and contribution tables. These examples diagnose information coverage; they do not establish that an omitted property is false or that a sentence causes a utility-prediction error.

| Outcome | Central information represented | Coverage or dilution concern |
| --- | --- | --- |
| Federal public-land fracking ban | Extraction restriction, federal scope, environmental protection | Enforcement, jobs and political disputes receive the same native sentence weight as the central prohibition. Their modality matters. The distinction from private/state lands is useful scope information. |
| Algal blooms disrupt ecosystems | Oxygen reduction, mortality, sunlight, food webs, water quality | Mechanistic and experiential effects can coexist; toxins and odors are possible, not inevitable. Repeated oxygen and mortality properties receive repeated native weight. |
| Malaria eradication | Disease elimination and prevention of illness/death | Many properties concern surveillance, funding and implementation requirements. These are characteristic process knowledge, whereas eradication is the stated end state. Equal pooling can give implementation properties substantial mass; no causal prediction claim follows. |
| Mind backups deleted | Loss of restoration copies and conditional recovery consequences | Preserving the difference between backup deletion and immediate destruction of the active mind is essential. Irreversibility depends on other copies. Modality should not be stripped by semantic matching. |
| Humans land on Mars | Crewed space travel and operation on another planet | Spacecraft, life support and planning recur, while radiation and future exploration are ancillary or conditional. Treating all consequences as certain would overstate the outcome. |
| Nausea for 30 minutes | Bodily discomfort, urge to vomit, activity interference | The explicit 30-minute duration is poorly recovered in the initial lists. Conditional dizziness, causes and recovery can dominate the finite list. A high pooled-vector cosine therefore need not imply complete preservation of quantity and timing. |

The primary correction is to measure support and recurrence explicitly and retain the unweighted baseline. No new family taxonomy or hand-selected salience score enters prediction. Read these cases alongside the separate evaluator's exact support judgments; disagreement with this inspection is retained rather than silently adjudicated from prediction performance.
