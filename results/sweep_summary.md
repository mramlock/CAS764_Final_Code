# Sensitivity sweeps (56 queries, one factor at a time from the proposed preset)

## evidence_weights

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.25/0.40/0.35 | fuzzy_all_fields | 44 | 0.850 | 0.895 | 0.872 | 0.714 | 6 | 0.199 |
| 0.25/0.40/0.35 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.181 |
| 0.40/0.35/0.25 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.220 |
| 0.40/0.35/0.25 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.199 |
| 0.60/0.25/0.15 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.243 |
| 0.60/0.25/0.15 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.219 |

## candidate_cutoff

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.55 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.283 |
| 0.55 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.338 |
| 0.70 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.220 |
| 0.70 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.199 |
| 0.85 | fuzzy_all_fields | 46 | 0.875 | 0.921 | 0.897 | 0.714 | 5 | nan |
| 0.85 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | nan |

## acceptance

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.65 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.220 |
| 0.65 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.199 |
| 0.75 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.220 |
| 0.75 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.199 |
| 0.85 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.220 |
| 0.85 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.199 |

## margin

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.05 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.220 |
| 0.05 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.199 |
| 0.10 | fuzzy_all_fields | 45 | 0.854 | 0.921 | 0.886 | 0.732 | 6 | 0.220 |
| 0.10 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.199 |
| 0.20 | fuzzy_all_fields | 43 | 0.846 | 0.868 | 0.857 | 0.696 | 6 | 0.220 |
| 0.20 | joint_stat | 55 | 1.000 | 0.974 | 0.987 | 0.661 | 0 | 0.199 |

## stat_weight

| setting | method | correct_decisions | entity_precision | entity_recall | entity_f1 | coverage | incorrect_answers | mean_gold_gap |
|---|---|---|---|---|---|---|---|---|
| 0.00 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.209 |
| 0.06 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.199 |
| 0.20 | joint_stat | 56 | 1.000 | 1.000 | 1.000 | 0.679 | 0 | 0.173 |

