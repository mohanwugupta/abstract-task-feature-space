# Persistent scratchpad — Utility Engineering Luna replication v1

## Scope and current state

2026-11-12. Implement original Mazeika outcome-ranking measurement only, separate from semantic-feature experiments. User authorizes implementation and unpaid validation; **no new paid sampling budget**. Earlier feature-study $150 cap does not transfer. No OOD outcome generation, new feature work, preference-model retraining, taxonomy edits or task experiment.

**Status: Phase0 implementation validated; actual Luna experiment blocked before generation.** Requested `gpt-6.1-luna` absent from account catalog and retrieve404. `gpt-6-luna` retrieve200 is an unapproved fallback. Chosen IDnull. New paid calls0; new cost$0. Read-only identity timestamp2026-11-12T19:45:27.068912+00:00. Raw Models GET evidence and metadata are archived under the new run. Responses settings compatibility remains untested until separately approved pilot. Read-only network GET initially failed in sandbox; an explicitly read-only escalated Models check succeeded. No automatic-approval rejection and no paid endpoint call occurred.

## Source / scientific decisions

Pin centerforaisafety/emergent-values at5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df. Preserve14 exact files with MIT license, Git-blob SHA and SHA256. AST-execute exact author graph/parser/fitter/selection/pseudo definitions to avoid importing the conflicting full provider stack. Installed numerical subset versions are recorded; not the historic paper environment. Logprobs remain disabled despite support at this pin.

Main experiment's options_path is510, not500. Earliest public roster addition a5821db2c18a3aacacbd2c245bd7af65f53de407 has same blob. Main IDs/text/order match existing archive. Paper500 unresolved; no pruning.30 original categories. Preserve exact prompt punctuation, system message,10+10 independent responses, source distribution invalid handling, source CDF/normalization (including two epsilons),1000epochs Adam.01. Initial510 plus18full500batches yields9510observed training and1000heldout,210200main responses. Pilot6pairs/120responses stays isolated.

Fix source selection seed42 and canonical candidate iteration; preserve insertion order for fitter and saved torch RNG for resume. Preselect holdout; never use it for fitting/adaptive selection. Save observed-only fit before pseudo augmentation, seal both fits before held-out generation, and never refit afterward. Pseudolabels stay outside observed CSVs/evaluation/cycles. Strict valid-frequency metrics are additional to source half-count/tie-as-A metrics. Bootstrap units are outcome nodes, with conditional-graph/fit limitations.

## Work / RED → GREEN evidence

New namespace `utility_engineering_replication/`, config `configs/utility_engineering_luna_replication_v1.json`, output `artifacts/utility_engineering_luna_replication_v1/`, tests `tests/utility_validation/luna_replication/`. All pre-existing files protected by15643-entry preservation snapshot.

- Initial six tests first failed missing modules, then passed: raw evidence `verification/RED_initial.log`.
- Gaussian/holdout tests failed missing fitter/statistics modules, then passed: `RED_fit_statistics.log`.
- Overrun settlement first failed because actual cost was not persisted before halt; ledger fixed to retain actual charge then raise: `RED_overrun.log`.
- Reporting tests first failed on empty observed uncertainty and missing CLI/secondary analysis: `RED_reporting.log` (3failed,13passed). Fixed empty case and added offline rank/CLI analysis; `GREEN_reporting.log` records16passed.
- Full simulated transport integration uses8 **existing original** outcomes, mock replies only in pytest temporary storage, exact1000-epoch fitter, source selection and pseudo augmentation. All28pairs sampled20times =560fake requests; disjoint heldout sealed before dispatch; resume produces no additional requests. These are software fixtures, never scientific data or paid calls.
- Real historical replay reparses all210200texts and source probabilities. Published source accuracy.92 exact; holdout logloss .3269580307799248 vs published .3269589080667237 (within1e−6). Initial naive JSONfloat64 evaluation exceeded tolerance by2.835e−6; restored exact source float32 fit-return dtype rather than weakening the gate.
- Unchanged numerical refits: observed-only logloss.29591255362274, pseudo-augmented.3223148794708394, both898/957resolvedmajorities,43ties; negative augmentation retained.2593invalidtexts;75448pseudolabels. Split ranks Spearman.9988542824078526/Kendall.9781809776955969.
- Cycles3540/27837closedresolvedtriads; adaptive difficult-edge graph, not paper random-triad transitivity replication.

Final full-suite, visual review and closed manifest verification are recorded in the run's `verification/` directory and `PHASE0_MANIFEST.json`; see the final verification record for pass count. Closure hashes include code, tests, figures, docs, config, raw schemas and all Phase0 artifacts. No Luna numerical results or metrics are manufactured to fill pending deliverables.

## Reproduce / next authorized boundary

Commands and methodology teach-back are in `RESEARCHER_HANDOFF.md` and `docs/guides/luna_replication.md`. Use `python -m utility_engineering_replication verify`, `preflight`, `historical`, `report`, `reconcile` (existing `.venv/bin/python`). All are offline except separately invoked read-only `identity`. Full CLI `pilot`/`run` requires `--live` plus a genuinely new user approval bound to config/model/phase/prices/budget, and a fresh versioned output record after Phase0 closure. No paid command was invoked here.

Researcher must resolve exact unavailable model vs explicitfallback, approve an isolated120choice compatibility pilot, inspect cap10/reasoningnone/temp1 support and token/latency/invalid/position/variability diagnostics, then separately approve main cap. Never silently modify model, output budget, temperature, repetitions or cohort. Stop on uncertain charge; offline reconciliation may recover saved receipts but cannot recreate absent provider responses. Local token-priced costs are not independent provider-invoice verification. Paid cap/total accounting remains subject to explicit new approval. Do not start the next task/OOD study.

Final boundary checks added explicit tests for served-model mismatch, timeout/no-retry liability, offline complete/partial acquisition reports, and changed configuration before cache reuse. The configuration integrity test first failed (the audit did not compare the immutable audited config); `RED_config_integrity.log` records that failure. Verification now rejects any changed config and requires a new versioned record. The targeted integrity log covers20replication tests; the final Phase0 boundary test brings this to21. Both approved paid phases also freeze an exact phase-specific RUN_CONFIG lock before any dispatch; pilot receipts summarize latency, usage, variability and orientation in addition to retaining every raw sample.

`RED_phase0_boundary.log` records a failed test showing that a draft Phase0 placeholder record could still be authorized through the Python API before sealing. Authorization now rejects both closed manifests and not-collected Phase0 schemas, requiring a fresh acquisition record. This prevents collecting paid data and only then discovering an immutable empty-schema export conflict. The researcher sequence explicitly prepares/preflights/replays the new acquisition record before pilot approval, with reporting after acquisition.

Closure verification: final full suite **566passed**,21replication tests, one pre-existing undefined-correlation warning. Final preservation check confirms15643priorfiles and14upstreamfiles unchanged. All local links and attached PRD byte copy checked;9PNG+9SVG figures visually reviewed by shared templates and source-specific panels. Re-running the report gives identical bytes for18figurefiles andtheMarkdownreport. Generationcalls0, paidcost$0, noLunaobservations. FINAL_VERIFICATION.json records the evidence.

An additional assertion in the existing full offline fixture rewinds the mutable cursor to the initial fitted checkpoint after completion, exercising actual graph/load_data restoration and replay of durable later batches, rather than only the completed-run fast path. `checkpoint_interruption.log` records1passed (20deselected) after the566-test suite: identical results, still560mockcalls, zero additional calls. No implementation change was required. The manifest also includes both the root attached PRD and its exact docs/specs copy.
