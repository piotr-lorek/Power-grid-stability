# Multi-seed benchmark (10 seeds)

Seeds 43 to 52. Each seed has its own stratified 60/20/20 split, every model is refitted on that split's training rows and scored on its test rows. Mean ± sd over seeds. The splits redraw the same 10,000 rows, so the seeds are not independent and the sd understates the uncertainty about new data.

## Models (test rows)

| model | accuracy | macro_f1 | roc_auc | brier | ece | n_missed | false_alarms | flip_rate |
|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.8099 ± 0.0083 | 0.7907 ± 0.0096 | 0.8847 ± 0.0066 | 0.1307 ± 0.0041 | 0.0266 ± 0.0039 | 163.1 ± 7.9 | 217.0 ± 12.9 | 0.0324 ± 0.0085 |
| hist_gradient_boosting | 0.9404 ± 0.0053 | 0.9350 ± 0.0058 | 0.9878 ± 0.0017 | 0.0426 ± 0.0031 | 0.0149 ± 0.0046 | 48.2 ± 7.1 | 71.0 ± 7.2 | 0.1265 ± 0.0057 |
| course_mlp | 0.8153 ± 0.0113 | 0.7974 ± 0.0133 | 0.8899 ± 0.0077 | 0.1292 ± 0.0040 | 0.0509 ± 0.0134 | 164.8 ± 16.8 | 204.7 ± 23.2 | 0.0977 ± 0.0121 |
| tuned_mlp | 0.9434 ± 0.0080 | 0.9386 ± 0.0087 | 0.9881 ± 0.0026 | 0.0407 ± 0.0046 | 0.0114 ± 0.0030 | 53.3 ± 9.1 | 59.9 ± 10.6 | 0.0973 ± 0.0097 |
| plain_mlp | 0.9551 ± 0.0061 | 0.9514 ± 0.0066 | 0.9922 ± 0.0020 | 0.0337 ± 0.0054 | 0.0185 ± 0.0068 | 44.4 ± 11.4 | 45.4 ± 7.8 | 0.1017 ± 0.0125 |
| augmented_mlp | 0.9700 ± 0.0050 | 0.9676 ± 0.0053 | 0.9966 ± 0.0009 | 0.0222 ± 0.0033 | 0.0112 ± 0.0047 | 31.9 ± 8.7 | 28.0 ± 7.3 | 0.0596 ± 0.0089 |
| symmetric_net | 0.9743 ± 0.0043 | 0.9722 ± 0.0046 | 0.9974 ± 0.0008 | 0.0191 ± 0.0032 | 0.0109 ± 0.0030 | 26.6 ± 11.1 | 24.8 ± 8.5 | 0.0000 ± 0.0000 |

## Paired comparisons

Wins are seeds where the first system is strictly better (lower for brier, ece and error counts). Mean is the mean difference, first minus second.

| comparison | metric | mean difference | wins | ties | losses |
|---|---|---|---|---|---|
| symmetric_net vs tuned_mlp | accuracy | 0.0309 ± 0.0077 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | macro_f1 | 0.0336 ± 0.0084 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | roc_auc | 0.0093 ± 0.0022 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | brier | -0.0216 ± 0.0044 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | ece | -0.0006 ± 0.0046 | 6 of 10 | 0 | 4 |
| symmetric_net vs tuned_mlp | n_missed | -26.7 ± 11.9 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | false_alarms | -35.1 ± 11.5 | 10 of 10 | 0 | 0 |
| symmetric_net vs augmented_mlp | accuracy | 0.0042 ± 0.0037 | 8 of 10 | 0 | 2 |
| symmetric_net vs augmented_mlp | macro_f1 | 0.0046 ± 0.0040 | 8 of 10 | 0 | 2 |
| symmetric_net vs augmented_mlp | roc_auc | 0.0008 ± 0.0005 | 10 of 10 | 0 | 0 |
| symmetric_net vs augmented_mlp | brier | -0.0031 ± 0.0020 | 10 of 10 | 0 | 0 |
| symmetric_net vs augmented_mlp | ece | -0.0003 ± 0.0051 | 6 of 10 | 0 | 4 |
| symmetric_net vs augmented_mlp | n_missed | -5.3 ± 8.3 | 9 of 10 | 0 | 1 |
| symmetric_net vs augmented_mlp | false_alarms | -3.2 ± 7.1 | 7 of 10 | 1 | 2 |
| symmetric_net vs plain_mlp | accuracy | 0.0192 ± 0.0042 | 10 of 10 | 0 | 0 |
| symmetric_net vs plain_mlp | macro_f1 | 0.0208 ± 0.0044 | 10 of 10 | 0 | 0 |
| symmetric_net vs plain_mlp | roc_auc | 0.0052 ± 0.0012 | 10 of 10 | 0 | 0 |
| symmetric_net vs plain_mlp | brier | -0.0146 ± 0.0033 | 10 of 10 | 0 | 0 |
| symmetric_net vs plain_mlp | ece | -0.0076 ± 0.0060 | 9 of 10 | 0 | 1 |
| symmetric_net vs plain_mlp | n_missed | -17.8 ± 12.5 | 9 of 10 | 0 | 1 |
| symmetric_net vs plain_mlp | false_alarms | -20.6 ± 10.1 | 10 of 10 | 0 | 0 |
| augmented_mlp vs plain_mlp | accuracy | 0.0150 ± 0.0024 | 10 of 10 | 0 | 0 |
| augmented_mlp vs plain_mlp | macro_f1 | 0.0162 ± 0.0026 | 10 of 10 | 0 | 0 |
| augmented_mlp vs plain_mlp | roc_auc | 0.0044 ± 0.0013 | 10 of 10 | 0 | 0 |
| augmented_mlp vs plain_mlp | brier | -0.0115 ± 0.0024 | 10 of 10 | 0 | 0 |
| augmented_mlp vs plain_mlp | ece | -0.0073 ± 0.0038 | 10 of 10 | 0 | 0 |
| augmented_mlp vs plain_mlp | n_missed | -12.5 ± 8.6 | 9 of 10 | 0 | 1 |
| augmented_mlp vs plain_mlp | false_alarms | -17.4 ± 7.4 | 10 of 10 | 0 | 0 |
| plain_mlp vs tuned_mlp | accuracy | 0.0117 ± 0.0056 | 10 of 10 | 0 | 0 |
| plain_mlp vs tuned_mlp | macro_f1 | 0.0128 ± 0.0061 | 10 of 10 | 0 | 0 |
| plain_mlp vs tuned_mlp | roc_auc | 0.0041 ± 0.0018 | 10 of 10 | 0 | 0 |
| plain_mlp vs tuned_mlp | brier | -0.0070 ± 0.0036 | 10 of 10 | 0 | 0 |
| plain_mlp vs tuned_mlp | ece | 0.0070 ± 0.0072 | 1 of 10 | 0 | 9 |
| plain_mlp vs tuned_mlp | n_missed | -8.9 ± 7.9 | 9 of 10 | 0 | 1 |
| plain_mlp vs tuned_mlp | false_alarms | -14.5 ± 9.3 | 9 of 10 | 0 | 1 |
| tuned_mlp/original: hybrid vs model alone at the same coverage | accuracy_decided | -0.0069 ± 0.0020 | 0 of 10 | 0 | 10 |
| tuned_mlp/delay_gain: hybrid vs model alone at the same coverage | accuracy_decided | -0.0026 ± 0.0016 | 0 of 10 | 1 | 9 |
| symmetric_net/original: hybrid vs model alone at the same coverage | accuracy_decided | -0.0055 ± 0.0010 | 0 of 10 | 0 | 10 |
| symmetric_net/delay_gain: hybrid vs model alone at the same coverage | accuracy_decided | -0.0021 ± 0.0015 | 0 of 10 | 2 | 8 |

## Abstention (test rows)

`mlp_same_coverage_accuracy` is the accuracy of the model alone on the same number of cases, taken by largest |p - 0.5|. `seeds` counts the seeds with a value.

| model/rule set | coverage | accuracy_decided | n_missed | mlp_same_coverage_accuracy | seeds |
|---|---|---|---|---|---|
| rules_only/original | 0.2989 ± 0.0070 | 0.8863 ± 0.0124 | 50.8 ± 7.4 | n/a | 10 |
| rules_only/delay_gain | 0.5371 ± 0.0097 | 0.9663 ± 0.0041 | 20.9 ± 4.0 | n/a | 10 |
| tuned_mlp/none | 0.8826 ± 0.0090 | 0.9803 ± 0.0044 | 15.0 ± 4.2 | 0.9803 ± 0.0044 | 10 |
| tuned_mlp/original | 0.8696 ± 0.0078 | 0.9760 ± 0.0053 | 19.8 ± 4.7 | 0.9829 ± 0.0042 | 10 |
| tuned_mlp/delay_gain | 0.8893 ± 0.0083 | 0.9760 ± 0.0054 | 20.4 ± 5.2 | 0.9787 ± 0.0047 | 10 |
| symmetric_net/none | 0.9555 ± 0.0089 | 0.9892 ± 0.0026 | 9.9 ± 5.0 | 0.9892 ± 0.0026 | 10 |
| symmetric_net/original | 0.9294 ± 0.0078 | 0.9881 ± 0.0030 | 10.9 ± 5.4 | 0.9936 ± 0.0026 | 10 |
| symmetric_net/delay_gain | 0.9484 ± 0.0087 | 0.9885 ± 0.0030 | 11.5 ± 5.8 | 0.9906 ± 0.0025 | 10 |

Seeds where the original rule selection raised: none.

## Risk-coverage: accuracy on the most confident cases

| model | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tuned_mlp | 0.9998 | 0.9995 | 0.9991 | 0.9978 | 0.9962 | 0.9941 | 0.9913 | 0.9857 | 0.9768 | 0.9630 | 0.9434 |
| symmetric_net | 1.0000 | 1.0000 | 0.9999 | 0.9998 | 0.9998 | 0.9996 | 0.9994 | 0.9986 | 0.9962 | 0.9902 | 0.9743 |
| hist_gradient_boosting | 0.9999 | 0.9999 | 0.9995 | 0.9992 | 0.9983 | 0.9958 | 0.9914 | 0.9846 | 0.9747 | 0.9602 | 0.9404 |

## Accuracy by |stab| quintile (post hoc; 1 = closest to the stability boundary)

| model | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| tuned_mlp | 0.7615 ± 0.0336 | 0.9638 ± 0.0094 | 0.9928 ± 0.0038 | 0.9990 ± 0.0013 | 1.0000 ± 0.0000 |
| symmetric_net | 0.8765 ± 0.0187 | 0.9960 ± 0.0039 | 0.9990 ± 0.0013 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## Permutation importance of the symmetric net (accuracy drop)

| group | accuracy drop |
|---|---|
| producer_tau | 0.1359 ± 0.0058 |
| producer_g | 0.1081 ± 0.0037 |
| consumer_tau | 0.2818 ± 0.0088 |
| consumer_g | 0.2300 ± 0.0060 |
| consumer_p | 0.0007 ± 0.0014 |
