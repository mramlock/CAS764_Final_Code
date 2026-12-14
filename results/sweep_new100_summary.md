# Sensitivity sweeps (100 queries, one factor at a time from the proposed preset)

## evidence_weights

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.25/0.40/0.35 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.25/0.40/0.35 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |
| 0.40/0.35/0.25 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.40/0.35/0.25 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |
| 0.60/0.25/0.15 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.60/0.25/0.15 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |

## candidate_cutoff

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.55 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.296 |
| 0.55 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.271 |
| 0.70 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.70 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |
| 0.85 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | nan |
| 0.85 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | nan |

## acceptance

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.65 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.65 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |
| 0.75 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.75 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |
| 0.85 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.85 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |

## margin

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.05 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.05 | joint_stat | 99 | 0.985 | 1.000 | 0.993 | 0.670 | 1 | 0.195 |
| 0.10 | fuzzy_all_fields | 79 | 0.824 | 0.924 | 0.871 | 0.740 | 13 | 0.195 |
| 0.10 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |
| 0.20 | fuzzy_all_fields | 78 | 0.831 | 0.894 | 0.861 | 0.710 | 12 | 0.195 |
| 0.20 | joint_stat | 98 | 1.000 | 0.970 | 0.985 | 0.640 | 0 | 0.195 |

## stat_weight

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.00 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |
| 0.06 | joint_stat | 100 | 1.000 | 1.000 | 1.000 | 0.660 | 0 | 0.195 |
| 0.20 | joint_stat | 99 | 0.985 | 1.000 | 0.993 | 0.670 | 1 | 0.195 |

