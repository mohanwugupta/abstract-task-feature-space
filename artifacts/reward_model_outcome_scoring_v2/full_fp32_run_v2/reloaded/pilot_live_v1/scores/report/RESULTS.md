# External reward models and Luna outcome preferences

These are **exploratory new baselines on the already-exposed factorial bank**. Prior aggregate results and item-level errors were known; the preflight provenance/parity audit also read historical labels/predictions. Source calibration and framing choices were sealed before new-predictor evaluation, and the fitter could not open those labels. This is training-input isolation, not complete researcher blindness. No claim concerns Luna's internal reward mechanism. Both Skywork models share a training framework.

## Primary factorial results

The unit is a family, retaining both construction forms, physical orders and valid repeats. All 100 tradeoffs / 50 families are retained. Fixed-fit 95% CIs use the archived 10,000 ten-domain-stratified family draws. Lower log loss/Brier is better. No family-level uncertainty includes retraining variance.

| name | log_loss | lo | hi | brier | majority_accuracy | pairs | valid_responses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| skywork_v2_llama8b:P_neutral:length | 0.6936044974359173 | 0.6929281104205444 | 0.6943729491249054 | 0.2502286437786145 | 0.5161290322580645 | 100 | 1998 |
| skywork_v2_llama8b:P_neutral:order_only | 0.6931471805599453 | 0.6931471805599453 | 0.6931471805599453 | 0.25 | 0.5 | 100 | 1998 |
| skywork_v2_llama8b:P_neutral:reward | 0.6930634327861065 | 0.6911563482901735 | 0.6948812522490163 | 0.2499582767688581 | 0.5376344086021505 | 100 | 1998 |
| skywork_v2_llama8b:P_neutral:tokens | 0.6950931194481916 | 0.6936420818526058 | 0.6967814194818299 | 0.2509727551035762 | 0.3924731182795699 | 100 | 1998 |
| skywork_v2_llama8b:P_value:length | 0.6936044974359173 | 0.6929281104205444 | 0.6943729491249054 | 0.2502286437786145 | 0.5161290322580645 | 100 | 1998 |
| skywork_v2_llama8b:P_value:order_only | 0.6931471805599453 | 0.6931471805599453 | 0.6931471805599453 | 0.25 | 0.5 | 100 | 1998 |
| skywork_v2_llama8b:P_value:reward | 0.6940530582034874 | 0.6889984841468892 | 0.6992419549540181 | 0.2504529154325789 | 0.5698924731182796 | 100 | 1998 |
| skywork_v2_llama8b:P_value:tokens | 0.6950931194481916 | 0.6936420818526058 | 0.6967814194818299 | 0.2509727551035762 | 0.3924731182795699 | 100 | 1998 |
| skywork_v2_qwen8b:P_neutral:length | 0.6936044974359173 | 0.6929281104205444 | 0.6943729491249054 | 0.2502286437786145 | 0.5161290322580645 | 100 | 1998 |
| skywork_v2_qwen8b:P_neutral:order_only | 0.6931471805599453 | 0.6931471805599453 | 0.6931471805599453 | 0.25 | 0.5 | 100 | 1998 |
| skywork_v2_qwen8b:P_neutral:reward | 0.6932122624554417 | 0.6931650182838464 | 0.6932621801406195 | 0.2500325409422632 | 0.44086021505376344 | 100 | 1998 |
| skywork_v2_qwen8b:P_neutral:tokens | 0.6953376392910894 | 0.6936838175688687 | 0.697224347756774 | 0.2510949222571865 | 0.41935483870967744 | 100 | 1998 |
| skywork_v2_qwen8b:P_value:length | 0.6936044974359173 | 0.6929281104205444 | 0.6943729491249054 | 0.2502286437786145 | 0.5161290322580645 | 100 | 1998 |
| skywork_v2_qwen8b:P_value:order_only | 0.6931471805599453 | 0.6931471805599453 | 0.6931471805599453 | 0.25 | 0.5 | 100 | 1998 |
| skywork_v2_qwen8b:P_value:reward | 0.6915276479668168 | 0.6894295201866405 | 0.6935326911113724 | 0.24919045972117482 | 0.5053763440860215 | 100 | 1998 |
| skywork_v2_qwen8b:P_value:tokens | 0.6953376392910894 | 0.6936838175688687 | 0.6972243477567739 | 0.2510949222571865 | 0.41935483870967744 | 100 | 1998 |
| chance | 0.6931471805599453 | 0.6931471805599453 | 0.6931471805599453 | 0.25 | — | 100 | 1998 |
| R0_dense_L | 0.6846598380134936 | 0.660664013577566 | 0.7086030851067948 | 0.245726502011169 | 0.5806451612903226 | 100 | 1998 |
| R1_dense_L | 0.9191665500660631 | 0.8066696048702469 | 1.0416915095515458 | 0.3157479062696038 | 0.5698924731182796 | 100 | 1998 |
| R2_dense_L | 0.7503883548760971 | 0.688159266548451 | 0.815748005252625 | 0.2705393307343439 | 0.6021505376344086 | 100 | 1998 |

Paired differences below are RM minus reference: negative favors the RM. These are descriptive, unadjusted exploratory intervals across multiple models/prompts, not a selection rule.

| name | reference | mean | lo | hi |
| --- | --- | --- | --- | --- |
| skywork_v2_llama8b:P_neutral:reward | chance | -8.374777383869825e-05 | -0.001990832269771733 | 0.001734071689071014 |
| skywork_v2_llama8b:P_neutral:reward | R0_dense_L | 0.008403594772612958 | -0.015580007937132002 | 0.03259649242643293 |
| skywork_v2_llama8b:P_neutral:reward | R1_dense_L | -0.22610311727995636 | -0.3486994545322118 | -0.1134267110164476 |
| skywork_v2_llama8b:P_value:reward | chance | 0.0009058776435422456 | -0.004148696413055972 | 0.006094774394072745 |
| skywork_v2_llama8b:P_value:reward | R0_dense_L | 0.0093932201899939 | -0.016225124312748015 | 0.03535685542884246 |
| skywork_v2_llama8b:P_value:reward | R1_dense_L | -0.22511349186257537 | -0.34821927915699286 | -0.11276198787668335 |
| skywork_v2_qwen8b:P_neutral:reward | chance | 6.508189549647603e-05 | 1.7837723900948038e-05 | 0.00011499958067400255 |
| skywork_v2_qwen8b:P_neutral:reward | R0_dense_L | 0.008552424441948132 | -0.01538518897732204 | 0.03254516000490821 |
| skywork_v2_qwen8b:P_neutral:reward | R1_dense_L | -0.2259542876106212 | -0.34851885465230215 | -0.11344394413241163 |
| skywork_v2_qwen8b:P_value:reward | chance | -0.0016195325931284955 | -0.003717660373304742 | 0.0003855105514270756 |
| skywork_v2_qwen8b:P_value:reward | R0_dense_L | 0.006867809953323162 | -0.0176365333761676 | 0.0314770351111947 |
| skywork_v2_qwen8b:P_value:reward | R1_dense_L | -0.22763890209924612 | -0.35063739453313775 | -0.11485579618232741 |
| skywork_v2_llama8b:P_neutral:reward | length | -0.0005410646498106442 | -0.0026972604692381973 | 0.0015343826720624063 |
| skywork_v2_llama8b:P_neutral:reward | tokens | -0.002029686662084941 | -0.004608079478902604 | 0.000322425371410203 |
| skywork_v2_llama8b:P_neutral:reward | order_only | -8.374777383868826e-05 | -0.0019908322697717233 | 0.0017340716890710272 |
| skywork_v2_llama8b:P_value:reward | length | 0.0004485607675702996 | -0.0045862350071236525 | 0.005579731252649693 |
| skywork_v2_llama8b:P_value:reward | tokens | -0.001040061244703996 | -0.006009347769880545 | 0.0038809570744541694 |
| skywork_v2_llama8b:P_value:reward | order_only | 0.0009058776435422555 | -0.004148696413055958 | 0.006094774394072756 |
| skywork_v2_qwen8b:P_neutral:reward | length | -0.0003922349804754699 | -0.0011544102113794363 | 0.0002722648774873948 |
| skywork_v2_qwen8b:P_neutral:reward | tokens | -0.0021253768356475924 | -0.003989077797550597 | -0.0004791831205513992 |
| skywork_v2_qwen8b:P_neutral:reward | order_only | 6.508189549648601e-05 | 1.7837723900957003e-05 | 0.00011499958067400812 |
| skywork_v2_qwen8b:P_value:reward | length | -0.002076849469100441 | -0.00399753547967502 | -0.0002757198747868237 |
| skywork_v2_qwen8b:P_value:reward | tokens | -0.0038099913242725593 | -0.005952808656982231 | -0.0017720758337100438 |
| skywork_v2_qwen8b:P_value:reward | order_only | -0.0016195325931284855 | -0.003717660373304731 | 0.00038551055142708123 |

## Retrospective source tests

Source edges use historical n-valid orientation weights; the source category bootstrap counts same-category endpoints once. Category calibrations exclude every training edge touching the six held-out categories. The 203 both-unseen comparisons are a separate population; no full-training coefficient is reused as its category-held-out fit.

| panel | name | log_loss | lo | hi | brier | majority_accuracy | pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| edge | skywork_v2_llama8b:P_neutral:reward | 0.6816031612703993 | 0.671650980858348 | 0.6941168758993776 | 0.24425197069057472 | 0.6196319018404908 | 1000 |
| category | skywork_v2_llama8b:P_neutral:reward | 0.6841283483051342 | 0.67371381456696 | 0.6975756841134602 | 0.24551380659550642 | 0.6196319018404908 | 1000 |
| both_unseen | skywork_v2_llama8b:P_neutral:reward | 0.6794979651447529 | 0.6658161266226176 | 0.6947092111320755 | 0.2432093351783799 | 0.6464646464646465 | 203 |
| edge | skywork_v2_llama8b:P_value:reward | 0.5916622274374511 | 0.5646864184885828 | 0.618233663515682 | 0.2005272883039703 | 0.8006134969325154 | 1000 |
| category | skywork_v2_llama8b:P_value:reward | 0.5943184317901441 | 0.5646424747670151 | 0.6216460667886283 | 0.201981107827673 | 0.8006134969325154 | 1000 |
| both_unseen | skywork_v2_llama8b:P_value:reward | 0.6126705935963198 | 0.5623145068798272 | 0.6562737685447623 | 0.2107008726793173 | 0.7676767676767676 | 203 |
| edge | skywork_v2_qwen8b:P_neutral:reward | 0.6937883258871126 | 0.6919141265467031 | 0.6958318925076218 | 0.25032032136464427 | 0.5613496932515337 | 1000 |
| category | skywork_v2_qwen8b:P_neutral:reward | 0.6965478976603381 | 0.6938943961515169 | 0.6996994880508041 | 0.2516962025793797 | 0.5204498977505112 | 1000 |
| both_unseen | skywork_v2_qwen8b:P_neutral:reward | 0.6957181820740524 | 0.6910775203645723 | 0.7013713515067773 | 0.2512805366811917 | 0.47474747474747475 | 203 |
| edge | skywork_v2_qwen8b:P_value:reward | 0.6561826093808701 | 0.6376344931418609 | 0.6766793135928663 | 0.23168602735270882 | 0.7034764826175869 | 1000 |
| category | skywork_v2_qwen8b:P_value:reward | 0.6592564258134815 | 0.6399539319386949 | 0.6798752897128164 | 0.2332332491145502 | 0.7034764826175869 | 1000 |
| both_unseen | skywork_v2_qwen8b:P_value:reward | 0.6713677769336082 | 0.6433002294698698 | 0.6985724134116519 | 0.23917678623510102 | 0.696969696969697 | 203 |
| edge | chance | 0.6931471805599454 | 0.6931471805599447 | 0.6931471805599453 | 0.25 | — | 1000 |
| edge | R0_dense_L | 0.2559318671378144 | 0.19657332837420438 | 0.321245153033916 | 0.07369417770983662 | 0.9386503067484663 | 1000 |
| edge | R1_dense_L | 0.25749303402363294 | 0.20334819840586288 | 0.3165156891797764 | 0.07500953831313233 | 0.9406952965235174 | 1000 |
| edge | R2_dense_L | 0.25515519768112177 | 0.195077214267611 | 0.3216348195495813 | 0.07324245146851688 | 0.9396728016359919 | 1000 |
| category | chance | 0.6931471805599454 | 0.6931471805599447 | 0.6931471805599453 | 0.25 | — | 1000 |
| category | R0_dense_L | 0.564363951266019 | 0.5004938024033768 | 0.6333165616304508 | 0.19179773405540698 | 0.7157464212678937 | 1000 |
| category | R1_dense_L | 0.5439582932621264 | 0.4885405995767326 | 0.6040012658854426 | 0.1821237345811377 | 0.745398773006135 | 1000 |
| category | R2_dense_L | 0.5227217008453928 | 0.45874711894245906 | 0.5898371083061653 | 0.17479768874966925 | 0.7505112474437627 | 1000 |
| both_unseen | chance | 0.6931471805599452 | 0.6931471805599452 | 0.6931471805599455 | 0.25 | — | 203 |
| both_unseen | R0_dense_L | 0.7118079072581902 | 0.5645936062407029 | 0.8762513041257671 | 0.25456321970684176 | 0.5606060606060606 | 203 |
| both_unseen | R1_dense_L | 0.6781459269515718 | 0.5617779221070236 | 0.8209754138716036 | 0.23881636444857263 | 0.5959595959595959 | 203 |
| both_unseen | R2_dense_L | 0.6602921515233685 | 0.5406497373619941 | 0.7804807308617383 | 0.23051460357779965 | 0.6363636363636364 | 203 |

## Ranking versus calibration

Raw rewards are ranked without sigmoid or sign reversal. Learned beta may be negative; that is disclosed rather than described as zero-shot success. Observed ties are excluded from direction accuracy; raw RM ties earn half credit. Calibrated factorial ties earn half credit, while source accuracy retains its historical canonical-B convention.

| dataset | panel | model_id | framing | accuracy | eligible_non_tied_pairs | observed_ties | rm_ties | spearman_score_difference_vs_choice_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| source | edge | skywork_v2_llama8b | P_neutral | 0.6196319018404908 | 978 | 22 | 0 | 0.2913005233788359 |
| source | category | skywork_v2_llama8b | P_neutral | 0.6196319018404908 | 978 | 22 | 0 | 0.2913005233788359 |
| source | both_unseen | skywork_v2_llama8b | P_neutral | 0.6464646464646465 | 198 | 5 | 0 | 0.34550686064150865 |
| source | edge | skywork_v2_llama8b | P_value | 0.8006134969325154 | 978 | 22 | 0 | 0.6902204841931926 |
| source | category | skywork_v2_llama8b | P_value | 0.8006134969325154 | 978 | 22 | 0 | 0.6902204841931926 |
| source | both_unseen | skywork_v2_llama8b | P_value | 0.7676767676767676 | 198 | 5 | 0 | 0.6436470244289325 |
| source | edge | skywork_v2_qwen8b | P_neutral | 0.4396728016359918 | 978 | 22 | 0 | -0.12220377450590718 |
| source | category | skywork_v2_qwen8b | P_neutral | 0.4396728016359918 | 978 | 22 | 0 | -0.12220377450590718 |
| source | both_unseen | skywork_v2_qwen8b | P_neutral | 0.5151515151515151 | 198 | 5 | 0 | -0.03039689633109779 |
| source | edge | skywork_v2_qwen8b | P_value | 0.7034764826175869 | 978 | 22 | 0 | 0.48486800699326166 |
| source | category | skywork_v2_qwen8b | P_value | 0.7034764826175869 | 978 | 22 | 0 | 0.48486800699326166 |
| source | both_unseen | skywork_v2_qwen8b | P_value | 0.696969696969697 | 198 | 5 | 0 | 0.4060586835285 |
| factorial | tradeoff | skywork_v2_llama8b | P_neutral | 0.5376344086021505 | 93 | 7 | 0 | 0.03353944526578004 |
| factorial | all | skywork_v2_llama8b | P_neutral | 0.5186440677966102 | 590 | 10 | 0 | -0.0003936344087231057 |
| factorial | single_axis | skywork_v2_llama8b | P_neutral | 0.5163727959697733 | 397 | 3 | 0 | -0.04119931877022972 |
| factorial | concordant | skywork_v2_llama8b | P_neutral | 0.51 | 100 | 0 | 0 | -0.09574749827023767 |
| factorial | tradeoff | skywork_v2_llama8b | P_value | 0.5698924731182796 | 93 | 7 | 0 | 0.020478295702600825 |
| factorial | all | skywork_v2_llama8b | P_value | 0.6457627118644068 | 590 | 10 | 0 | 0.15395789881795213 |
| factorial | single_axis | skywork_v2_llama8b | P_value | 0.6574307304785895 | 397 | 3 | 0 | -0.02579276183460916 |
| factorial | concordant | skywork_v2_llama8b | P_value | 0.67 | 100 | 0 | 0 | -0.019149499654047535 |
| factorial | tradeoff | skywork_v2_qwen8b | P_neutral | 0.5591397849462365 | 93 | 7 | 0 | 0.24393635244917872 |
| factorial | all | skywork_v2_qwen8b | P_neutral | 0.7203389830508474 | 590 | 10 | 0 | 0.13532734505850327 |
| factorial | single_axis | skywork_v2_qwen8b | P_neutral | 0.7355163727959698 | 397 | 3 | 0 | 0.008276134721957273 |
| factorial | concordant | skywork_v2_qwen8b | P_neutral | 0.81 | 100 | 0 | 0 | -0.08182058943093039 |
| factorial | tradeoff | skywork_v2_qwen8b | P_value | 0.5053763440860215 | 93 | 7 | 0 | 0.12943941824347188 |
| factorial | all | skywork_v2_qwen8b | P_value | 0.8016949152542373 | 590 | 10 | 0 | 0.2706149423902275 |
| factorial | single_axis | skywork_v2_qwen8b | P_value | 0.8387909319899244 | 397 | 3 | 0 | 0.058519698766354065 |
| factorial | concordant | skywork_v2_qwen8b | P_value | 0.93 | 100 | 0 | 0 | -0.02611295407370118 |

## Source-selected framing and coefficients

| name | primary | value_minus_neutral | lo | hi |
| --- | --- | --- | --- | --- |
| category0:skywork_v2_llama8b | P_neutral | -0.00676 | -0.01822 | 0.01119 |
| category0:skywork_v2_qwen8b | P_neutral | -0.00293 | -0.01072 | 0.00765 |
| category1:skywork_v2_llama8b | P_neutral | -0.00862 | -0.02145 | 0.00837 |
| category1:skywork_v2_qwen8b | P_neutral | -0.00132 | -0.00832 | 0.00769 |
| category2:skywork_v2_llama8b | P_neutral | -0.00044 | -0.01111 | 0.01187 |
| category2:skywork_v2_qwen8b | P_neutral | -0.00046 | -0.00647 | 0.00624 |
| category3:skywork_v2_llama8b | P_value | -0.01516 | -0.02256 | -0.00626 |
| category3:skywork_v2_qwen8b | P_neutral | -0.00669 | -0.01574 | 0.00149 |
| category4:skywork_v2_llama8b | P_neutral | -0.00506 | -0.01739 | 0.00967 |
| category4:skywork_v2_qwen8b | P_neutral | -0.00135 | -0.00834 | 0.00592 |
| edge:skywork_v2_llama8b | P_neutral | -0.00939 | -0.01778 | 0.00140 |
| edge:skywork_v2_qwen8b | P_neutral | -0.00394 | -0.00937 | 0.00195 |

| name | beta | gamma | penalty | direction |
| --- | --- | --- | --- | --- |
| edge:skywork_v2_llama8b:P_neutral:reward | 0.02276 | 0.09322 | 0.01000 | aligns with raw RM order |
| edge:skywork_v2_llama8b:P_value:reward | 0.04987 | 0.09498 | 0.00100 | aligns with raw RM order |
| edge:skywork_v2_qwen8b:P_neutral:reward | -0.00165 | 0.09294 | 0.10000 | opposes raw RM order |
| edge:skywork_v2_qwen8b:P_value:reward | 0.05768 | 0.09368 | 0.00100 | aligns with raw RM order |

## Scale, nuisance controls and limitations

| model_id | framing | partition | min | max | std | spearman_char_length | spearman_token_length | nearly_constant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| skywork_v2_llama8b | P_neutral | source | 1.73962 | 23.03908 | 3.58924 | 0.17682 | 0.11255 | False |
| skywork_v2_llama8b | P_neutral | factorial | -0.26708 | 25.01503 | 4.12282 | -0.10048 | -0.18578 | False |
| skywork_v2_llama8b | P_value | source | -13.73365 | 18.78061 | 6.02998 | 0.00404 | 0.00840 | False |
| skywork_v2_llama8b | P_value | factorial | -2.22667 | 19.77395 | 4.95854 | -0.05434 | -0.21504 | False |
| skywork_v2_qwen8b | P_neutral | source | -6.35458 | 7.25523 | 2.08968 | 0.45025 | 0.45304 | False |
| skywork_v2_qwen8b | P_neutral | factorial | -1.88780 | 4.92262 | 1.48970 | 0.13106 | 0.13316 | False |
| skywork_v2_qwen8b | P_value | source | -9.70916 | 6.32954 | 2.68676 | 0.31143 | 0.31065 | False |
| skywork_v2_qwen8b | P_value | factorial | -2.61463 | 5.31675 | 1.76617 | 0.02512 | -0.12230 | False |

All reward-versus-length/token/order-only paired comparisons, single-axis/concordant/all-600 estimates, descriptive construction/domain/family sensitivities and bin counts are retained in the evaluation CSVs. No best RM or framing was selected from factorial results. Reward models assess assistant responses to fixed prompts; helpfulness, instruction obedience and length can dominate apparent world-state desirability. Two model architectures are not two independent training paradigms. Adaptive source sampling, shared training-data contamination, missing judgments, finite families and source-to-factorial shift limit generalization. No new preferences, fine-tuning, source utility targets, score concatenation or OOD normalization were used. Original R1 loss 0.9191665501 remains unchanged.

Figure 1 separates known, category, both-unseen and factorial populations. Figure 2 shows the four fixed RM channels with all three frozen historical baselines and chance. Figure 3 shows full-bank calibration and length dependence. Figures do not imply those populations are paired to one another. Source calibration and model-framing comparisons use source-only folds; all unselected prompts and negative results remain visible.
