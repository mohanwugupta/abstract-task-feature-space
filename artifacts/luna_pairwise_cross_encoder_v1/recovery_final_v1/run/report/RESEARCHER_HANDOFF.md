# Pairwise cross-encoder versus independent outcome scoring

Primary exploratory difference (cross minus independent): **-0.000286**, fixed-fit 95% family CI [-0.002741, 0.002386]. Negative favors joint scoring. Evidence for a cross-encoder advantage is unpersuasive under this bounded regime. Preserve the result; do not expand the search or tune against the factorial errors.

Both architectures share the identical pinned pretrained ModernBERT encoder, first-CLS pooling, full-weight training and paired head seeds. The independent architecture computes scalar(A)−scalar(B); the cross-encoder jointly attends to each native tokenized text pair and subtracts the reverse-order joint score, divided by two. The learned display-position scalar is added for each actual source orientation. All fits use valid observed judgment counts and a global judgment-normalized binomial likelihood, not fitted utilities or pseudolabels. No free intercept.

## Primary results and seed variability

| architecture | seed | log_loss | lo | hi | brier | majority_accuracy | resolved_pairs | tied_pairs | valid_responses | mean_entropy | mean_confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent | 20261202 | 0.6952601992160554 | 0.6926888124111384 | 0.6978425282312971 | 0.25105595189481966 | 0.4838709677419355 | 93 | 7 | 1998 | 0.6929485571307797 | 0.507606966853906 |
| independent | 20261203 | 0.6919589411136974 | 0.6870217089509904 | 0.6962214688381649 | 0.24942094932427197 | 0.532258064516129 | 93 | 7 | 1998 | 0.6925261432383487 | 0.5107668249981648 |
| independent | 20261204 | 0.693755160711774 | 0.691377513219805 | 0.69595862325028 | 0.2503042008963647 | 0.5161290322580645 | 93 | 7 | 1998 | 0.6930102116898146 | 0.50642566499514 |
| independent | mean | 0.6935179924797209 | 0.6911418812034048 | 0.6957479877644913 | 0.25018578433927186 | 0.4838709677419355 | 93 | 7 | 1998 | 0.692978272844517 | 0.5066933839748945 |
| cross | 20261202 | 0.6925005752612049 | 0.6906948128501225 | 0.6943216552547896 | 0.24967669063686196 | 0.5053763440860215 | 93 | 7 | 1998 | 0.6929839315449426 | 0.5067673395716573 |
| cross | 20261203 | 0.6935610879907143 | 0.6921388971386176 | 0.6949436739956383 | 0.2502067102487886 | 0.543010752688172 | 93 | 7 | 1998 | 0.693040309037869 | 0.505164497875996 |
| cross | 20261204 | 0.6938875815533817 | 0.6919810122925099 | 0.6958810868418924 | 0.25037008455382825 | 0.45698924731182794 | 93 | 7 | 1998 | 0.6930402939966233 | 0.5055954717311065 |
| cross | mean | 0.6932320908579015 | 0.6922538205609302 | 0.6942414965314906 | 0.2500424402482708 | 0.5161290322580645 | 93 | 7 | 1998 | 0.6931056405868126 | 0.503643566044633 |
| R0_dense_L | frozen | 0.6781260442304738 | 0.6551280448714133 | 0.7013099524026165 | 0.24251484355691738 | 0.5806451612903226 | 93 | 7 | 1998 | 0.6767278540965784 | 0.5732667138061474 |
| R1_dense_L | frozen | 0.913025177848791 | 0.8007032015872655 | 1.0352739075457518 | 0.3133417783164572 | 0.5698924731182796 | 93 | 7 | 1998 | 0.5445414281187805 | 0.7195701376142394 |
| R2_dense_L | frozen | 0.7441749098732422 | 0.6811713232307258 | 0.8109469846984435 | 0.2673639320852483 | 0.6021505376344086 | 93 | 7 | 1998 | 0.6117104264480485 | 0.6596950265719094 |
| chance | fixed | 0.6931471805599463 | 0.6931471805599453 | 0.6931471805599454 | 0.25 | 0.5 | 93 | 7 | 1998 | 0.6931471805599463 | 0.5 |

## Paired contrasts

| first | second | delta_log_loss | lo | hi |
| --- | --- | --- | --- | --- |
| cross | independent | -0.0002859016218194066 | -0.0027406926602820403 | 0.0023858657551603896 |
| cross | chance | 8.491029795520966e-05 | -0.000893359999015178 | 0.001094315971545159 |
| cross | R0_dense_L | 0.01510604662742765 | -0.007949478860942329 | 0.03802583970652614 |
| cross | R1_dense_L | -0.2197930869908895 | -0.3421505706594291 | -0.1071626232748989 |
| cross | R2_dense_L | -0.0509428190153407 | -0.11833808461342925 | 0.012460758142604196 |
| independent | chance | 0.00037081191977461625 | -0.002005299356540452 | 0.0026008072045460547 |
| independent | R0_dense_L | 0.015391948249247056 | -0.0073487620012072765 | 0.038133430475463866 |
| independent | R1_dense_L | -0.2195071853690701 | -0.341659619771599 | -0.10741254621704464 |
| independent | R2_dense_L | -0.050656917393521295 | -0.11727684708042643 | 0.011784054892949385 |

## Training-seed variability

| architecture | metric | seed_count | seed_mean | seed_std | minimum | maximum |
| --- | --- | --- | --- | --- | --- | --- |
| independent | log_loss | 3 | 0.6936581003471756 | 0.0016527679209066633 | 0.6919589411136974 | 0.6952601992160554 |
| independent | brier | 3 | 0.2502603673718187 | 0.0008183821752885233 | 0.24942094932427197 | 0.25105595189481966 |
| independent | majority_accuracy | 3 | 0.510752688172043 | 0.024637503736321696 | 0.4838709677419355 | 0.532258064516129 |
| cross | log_loss | 3 | 0.6933164149351003 | 0.0007251519094245841 | 0.6925005752612049 | 0.6938875815533817 |
| cross | brier | 3 | 0.25008449514649295 | 0.0003624930060612476 | 0.24967669063686196 | 0.25037008455382825 |
| cross | majority_accuracy | 3 | 0.5017921146953405 | 0.04312261439253033 | 0.45698924731182794 | 0.543010752688172 |

## Generalization populations

| architecture | seed | population | subset | log_loss | lo | hi | brier | pairs | valid_responses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent | selected_fold | category | all | 0.6161208244670022 | 0.5805606261212692 | 0.6577039068092133 | 0.21340806954731908 | 1000 | 19999 |
| independent | selected_fold | category | both_unseen | 0.6852508733542193 | 0.6432177258353193 | 0.738826698361205 | 0.24630364347894296 | 203 | 4059 |
| independent | selected_fold | category | one_unseen | 0.598517382281731 | 0.554923216577583 | 0.6436839101539994 | 0.20503146135481812 | 797 | 15940 |
| independent | mean | known | all | 0.4693924845025323 | 0.42451837222664524 | 0.5225494176906976 | 0.14732030235784435 | 1000 | 19999 |
| independent | mean | factorial | all | 0.6913469711769501 | 0.6885321891430088 | 0.6938505061143531 | 0.24910348471023105 | 600 | 11988 |
| independent | mean | factorial | tradeoff | 0.6935179924797209 | 0.6911418812034048 | 0.6957479877644913 | 0.25018578433927186 | 100 | 1998 |
| independent | mean | factorial | single_axis | 0.6912901620940659 | 0.688584114619989 | 0.693741016699016 | 0.24907479784387182 | 400 | 7992 |
| independent | mean | factorial | concordant | 0.6894031862057144 | 0.684046091233789 | 0.6942881966849309 | 0.24813593254662764 | 100 | 1998 |
| cross | selected_fold | category | all | 0.6682345756135237 | 0.6397713162703665 | 0.6958871323140319 | 0.23774330223091572 | 1000 | 19999 |
| cross | selected_fold | category | both_unseen | 0.7003343378176063 | 0.6684686465775399 | 0.7343448541814062 | 0.2534298263336779 | 203 | 4059 |
| cross | selected_fold | category | one_unseen | 0.6600606148364611 | 0.6252824018403313 | 0.692744996454449 | 0.23374884794401993 | 797 | 15940 |
| cross | mean | known | all | 0.5289770089951736 | 0.4661516735754475 | 0.5911931215851061 | 0.17344901285474945 | 1000 | 19999 |
| cross | mean | factorial | all | 0.6934526053788261 | 0.6926188483020708 | 0.6942352426779604 | 0.25015270977349535 | 600 | 11988 |
| cross | mean | factorial | tradeoff | 0.6932320908579015 | 0.6922538205609302 | 0.6942414965314906 | 0.2500424402482708 | 100 | 1998 |
| cross | mean | factorial | single_axis | 0.693389965341386 | 0.6924958179154881 | 0.6942391990297241 | 0.25012139967124325 | 400 | 7992 |
| cross | mean | factorial | concordant | 0.6939236800495107 | 0.6922023423637634 | 0.6955082700761498 | 0.25038821970772807 | 100 | 1998 |

## Source-only selection

| architecture | learning_rate | epoch | judgment_logloss | n_valid |
| --- | --- | --- | --- | --- |
| cross | 0.000010 | 1 | 0.699875 | 329446 |
| independent | 0.000010 | 1 | 0.712361 | 329446 |

20 fold-training runs evaluated exactly two learning rates and epochs1–3 under the original five category folds. Hyperparameters and stopping epochs were chosen on excluded **original training edges**, never the 1,000 reserved responses. Source CV may include an edge in two excluded-category validation folds; pooled appearances are part of the predeclared selection objective, not independent test evidence. Five selected fold checkpoints per architecture yield exactly one reserved category forecast per edge, including203 both-unseen edges. Six final source fits supply individual seeds and equal-weight **probability** averages. Seed variability and family-bootstrap variability are distinct.

## Baseline comparability and interpretation

All primary loss/Brier calculations condition on physical order and weight actual valid judgments. R0/R1/R2 were recomputed from their archived oriented probabilities on exactly these rows. The historical R1 **marginal equal-order** result0.9191665501 is preserved under its original definition and must not be substituted for this conditional/judgment-weighted estimand. Majority accuracy excludes observed ties; bootstrap preserves50 families,10 domains, both constructions, with10,000 paired resamples. All600/single-axis/concordant/domain/construction/calibration results remain in the CSVs.

The factorial bank and historical results were already exposed, including during provenance verification. Training code is prevented from opening target sources and forecasts were sealed before this new evaluation, but this is not whole-project blindness or a fresh prospective confirmation. Architectural differences also change computation and expressive capacity; they do not isolate a single causal mechanism or show how Luna internally evaluates outcomes. Limited unique training identities, adaptive source sampling, construction/domain shifts, missing judgments and fixed-fit uncertainty limit conclusions. No automatic new experiment or additional model search follows.

Independent inference computes one scalar per unique outcome and reuses it across all pairs, preserving exact contribution reconstruction despite possible batch-shape rounding. Individual independent fits impose a scalar-value constraint; the predeclared probability average of three fits need not itself equal a single scalar-difference model. The ensemble summary is not presented as proof of transitive latent utilities.

## Reproduction and artifacts

Use the package README/RUNPOD_GUIDE and locked Pixi tasks. Dataset manifest and immutable plan are in the preflight directory; complete checkpoint/optimizer hashes and epoch logs are under selection/final. Predictions are in predictions/FORECASTS.json with PREDICTION_SEAL.json; source selection and final checkpoint seals precede evaluation. The ModernBERT model/tokenizer revision is `8949b909ec900327062f0ebf497f51aef5e6f0c8`. Code hashes, optimizer schedules, gamma, peak memory and timing are stored per fit. GPU spending, secondary durable checkpoint copy and Pod termination require operator receipts; this report does not infer them.

Teach-back: increasing an independently scored outcome changes every comparison involving that outcome. A cross-encoder can change its assessment according to the other outcome text, while reverse-pair subtraction still forces complementary swapped probabilities. The count-weighted loss gives each valid observed response equal weight. Source categories and outcome IDs are split metadata, never model inputs. All encoder weights and the newly initialized scalar head are trained; gamma models only presentation order from real crossed counts.
