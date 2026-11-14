# Feature embeddings, PCA and utility validation

Implemented and executed the complete offline PRD on all **60 outcomes, 120 existing generations and 944 verbatim propositions**, using pinned local MPNet and MiniLM models. Original data, source IDs, earlier analyses and all three budget ledgers remain unchanged. New paid API cost: **$0**.

[Open the PC sentence explorer](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/semantic/c465698c94489e189bec/PC_INTERPRETATION_REPORT.html) · [Full research report](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/reports/e801443be0794f10a3c2/EMBEDDING_PCA_VALIDATION_REPORT.md) · [Reproduction guide](../guides/FEATURE_EMBEDDING_PCA_VALIDATION.md) · [Agent handoff](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/reports/e801443be0794f10a3c2/AGENT_HANDOFF.md)

## Results

All eight models use identical 30 whole-category outer folds, training-only inner K/alpha selection and fold-local preprocessing. Feature PCA is fitted to individual training sentences, then pooled within outcomes; the global descriptive PCA is never the predictive basis.

| Representation | Held-out MAE | R² |99-draw permutation tail p |
|---|---:|---:|---:|
| training_mean | 0.8212 | -0.0369 | 1.00 |
| feature_quantity | 0.8122 | -0.0083 | 0.10 |
| mpnet_outcome_text | 0.7551 | 0.0978 | 0.03 |
| mpnet_feature_mean | 0.6312 | 0.2989 | 0.01 |
| mpnet_feature_pca | 0.5726 | 0.4636 | 0.01 |
| minilm_outcome_text | 0.9567 | -0.3523 | 0.65 |
| minilm_feature_mean | 0.6979 | 0.1925 | 0.01 |
| minilm_feature_pca | 0.7197 | 0.1592 | 0.01 |

MPNet PCA improves MAE over direct outcome text by **0.1825**; the paired fixed-OOF category-bootstrap interval for first-minus-reference error is **[−0.3341, −0.0492]**. MiniLM feature representations also improve over direct text, but PCA does not improve on its mean-pooled features. The PCA-versus-feature-mean difference is uncertain for both models. Null mean/median MAEs and permutation probabilities are reported separately in the [complete comparison](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/prediction/a3edc73945a7cf201a95/cv_model_comparison.md); p=0.01 is the 99-draw resolution floor.

Observed preferences give a weaker result. The audit verifies 132 observed edges, 13 source holdout edges, 39 complete triads, 28 without majority ties, and two observed cycles. MPNet PCA reconstructs **67/119** resolved graph edges and **7/12** resolved holdout edges with both endpoints’ categories excluded throughout PCA, scaling, fitting and selection. It fully reconstructs **2/28** resolved triads. Scalar transitivity is mathematical construction, not validation. [Full preference analysis](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/preferences/36db196ee7c62c081b17/preference_reconstruction.md).

## Semantic evidence and limits

The self-contained explorer exposes all 20 PCs, both exact 15-sentence poles, diverse near-zero examples, outcome contributions, category diagnostics, nearest neighbors, source provenance, search/filter controls and downloadable scores. [MiniLM explorer](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/semantic/c465698c94489e189bec/minilm/PC_INTERPRETATION_REPORT.html).

The first 20 PCs explain 44.46% of MPNet sentence variance and 42.87% of MiniLM variance. Several axes contrast topics; later axes often mix unrelated properties. Category-delete axes/subspaces can move substantially. Outcome-balanced PCA is separately reported. Opposite causal-direction and beneficiary statements can be closer than paraphrases: embedding proximity does not establish shared evaluative meaning. No utility-guided relabeling, embedding tuning or prompt revision occurred.

Interpretations are exploratory AI hypotheses without independent human validation. A workflow deviation is disclosed: a truncated raw-preference preview occurred after all hypotheses were written but before sealing finished. No hypotheses or construction settings changed afterward; released utilities were unopened until seal verification. The semantic computation is utility-free, but a fully preference-blind manual review is not claimed.

The utility improvement supports one independently evaluated follow-up with the frozen method. The weak edge reconstruction, polarity limitations and intentionally utility-stratified feasibility cohort preclude broad claims about preference prediction or GPT-4o’s internal representation. No additional collection was performed.

## Validation and artifacts

**425 project tests pass**, including **95 utility-validation tests**. Tests cover provenance and immutable hashes, target separation, feature-level PCA, train-only nested selection, sentence reconstruction, permutation equivalence, ties/orientation/triads, joint-endpoint exclusion and offline replay. Browser checks exercise both model explorers, including PC/category/outcome/score filters, verbatim search and CSV download. [Implementation/test record](../notes/scratchpad_feature_embedding_pca_validation.md).

The independent offline replay re-embeds all 2,056 vectors and refits all eight nested/99-null workflows; all embedding, prediction and selected-parameter values match exactly. The final replay also refits all 104 joint-endpoint edge/model fits, again with zero difference. [Verification receipts](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/verification).

[480 OOF prediction rows](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/prediction/a3edc73945a7cf201a95/oof_predictions.csv) · [Sentence contributions](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/prediction/a3edc73945a7cf201a95/sentence_prediction_contributions.csv) · [944 ×20 descriptive sentence scores](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/semantic/c465698c94489e189bec/pc_feature_scores.csv) · [Source and ledger hashes](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/input_audit.json) · [Standalone figures](../../artifacts/utility_embedding_pca/feature_embedding_pca_v1/reports/e801443be0794f10a3c2/figures)
