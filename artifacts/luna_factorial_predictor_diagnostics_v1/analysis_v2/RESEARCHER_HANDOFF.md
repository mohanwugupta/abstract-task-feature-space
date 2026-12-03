# Researcher handoff

Offline diagnostics complete. Read SUMMARY.md and the three figures; PAIR_DIAGNOSTICS.csv contains all600 pairs. All48 model/contrast published physical-order log-loss/Brier totals and every saved per-pair numerator were independently reconstructed to tolerance. Six raw response examples audit canonical/display orientation. No training, inference, API call, new outcome, preference, or paid resource was used.

| model | prescribed_direction_fraction | wrong_sign_fraction | correct_weak_fraction | mean_predicted_favorable | mean_observed_favorable_balanced | mean_signed_margin |
| --- | --- | --- | --- | --- | --- | --- |
| R0_dense_L | 0.510000 | 0.490000 | 0.304000 | 0.497454 | 0.994300 | -0.002546 |
| R1_dense_L | 0.454000 | 0.546000 | 0.062000 | 0.477836 | 0.994300 | -0.022164 |
| R2_dense_L | 0.396000 | 0.604000 | 0.092000 | 0.459007 | 0.994300 | -0.040993 |
| cross | 0.464000 | 0.536000 | 0.464000 | 0.499835 | 0.994300 | -0.000165 |
| independent | 0.546000 | 0.454000 | 0.538000 | 0.501214 | 0.994300 | 0.001214 |

Wrong-sign errors and insufficient margins are distinguishable here; causal and internal-representation explanations remain unresolved. The later-cell oracle is perfect on prescribed direction by construction, so sign accuracy is not proof of semantics. The known-constituent composition result is informative context with different supervision, not a pooled benchmark. Keep this analysis exploratory. See REPRODUCE.md for source commits, hashes, tests and read-only numerical replay.
