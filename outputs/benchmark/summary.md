# Multi-seed benchmark (10 seeds)

Seeds 42 to 51. Each seed has its own stratified 60/20/20 split, every model is refitted on that split's training rows and scored on its test rows. Mean ± sd over seeds.

## Models (test rows)

| model | accuracy | macro_f1 | roc_auc | brier | ece | n_missed | false_alarms | flip_rate |
|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.8109 ± 0.0084 | 0.7918 ± 0.0097 | 0.8855 ± 0.0072 | 0.1301 ± 0.0044 | 0.0259 ± 0.0051 | 162.2000 ± 8.5219 | 215.9000 ± 12.5738 | 0.0330 ± 0.0082 |
| hist_gradient_boosting | 0.9415 ± 0.0055 | 0.9362 ± 0.0060 | 0.9883 ± 0.0019 | 0.0419 ± 0.0033 | 0.0161 ± 0.0040 | 46.2000 ± 7.4803 | 70.8000 ± 7.2080 | 0.1257 ± 0.0046 |
| course_mlp | 0.8168 ± 0.0120 | 0.7994 ± 0.0138 | 0.8915 ± 0.0086 | 0.1284 ± 0.0045 | 0.0518 ± 0.0130 | 165.1000 ± 16.3873 | 201.2000 ± 21.5912 | 0.0991 ± 0.0122 |
| tuned_mlp | 0.9437 ± 0.0081 | 0.9390 ± 0.0089 | 0.9883 ± 0.0026 | 0.0403 ± 0.0047 | 0.0118 ± 0.0029 | 55.0000 ± 8.7178 | 57.6000 ± 11.3451 | 0.0963 ± 0.0100 |
| augmented_mlp | 0.9705 ± 0.0049 | 0.9681 ± 0.0052 | 0.9967 ± 0.0008 | 0.0218 ± 0.0031 | 0.0110 ± 0.0045 | 32.6000 ± 8.8343 | 26.4000 ± 7.0899 | 0.0596 ± 0.0089 |
| symmetric_net | 0.9741 ± 0.0047 | 0.9720 ± 0.0050 | 0.9974 ± 0.0008 | 0.0191 ± 0.0031 | 0.0111 ± 0.0028 | 27.5000 ± 11.5494 | 24.3000 ± 7.9449 | 0.0000 ± 0.0000 |

## Paired comparisons

Wins are seeds where the first system is strictly better (lower for brier, ece and error counts). Mean is the mean difference, first minus second.

| comparison | metric | mean difference | wins | ties | losses |
|---|---|---|---|---|---|
| symmetric_net vs tuned_mlp | accuracy | 0.0304 ± 0.0084 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | macro_f1 | 0.0330 ± 0.0091 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | roc_auc | 0.0091 ± 0.0024 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | brier | -0.0212 ± 0.0049 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | ece | -0.0007 ± 0.0046 | 6 of 10 | 0 | 4 |
| symmetric_net vs tuned_mlp | n_missed | -27.5000 ± 11.3944 | 10 of 10 | 0 | 0 |
| symmetric_net vs tuned_mlp | false_alarms | -33.3000 ± 13.4664 | 10 of 10 | 0 | 0 |
| tuned_mlp/none: hybrid vs model alone at the same coverage | accuracy_decided | 0.0000 ± 0.0000 | 0 of 10 | 10 | 0 |
| tuned_mlp/original: hybrid vs model alone at the same coverage | accuracy_decided | -0.0070 ± 0.0020 | 0 of 10 | 0 | 10 |
| tuned_mlp/delay_gain: hybrid vs model alone at the same coverage | accuracy_decided | -0.0025 ± 0.0017 | 0 of 10 | 1 | 9 |
| symmetric_net/none: hybrid vs model alone at the same coverage | accuracy_decided | 0.0000 ± 0.0000 | 0 of 10 | 10 | 0 |
| symmetric_net/original: hybrid vs model alone at the same coverage | accuracy_decided | -0.0055 ± 0.0010 | 0 of 10 | 0 | 10 |
| symmetric_net/delay_gain: hybrid vs model alone at the same coverage | accuracy_decided | -0.0023 ± 0.0014 | 0 of 10 | 1 | 9 |

## Abstention (test rows)

`mlp_same_coverage_accuracy` is the accuracy of the model alone on the same number of cases, taken by largest |p - 0.5|. `seeds` counts the seeds with a value.

| model/rule set | coverage | accuracy_decided | n_missed | mlp_same_coverage_accuracy | seeds |
|---|---|---|---|---|---|
| rules_only/original | 0.2988 ± 0.0070 | 0.8849 ± 0.0117 | 51.9000 ± 7.0467 | n/a | 10 |
| rules_only/delay_gain | 0.5385 ± 0.0078 | 0.9671 ± 0.0053 | 20.3000 ± 4.6679 | n/a | 10 |
| tuned_mlp/none | 0.8832 ± 0.0089 | 0.9807 ± 0.0045 | 15.5000 ± 4.3780 | 0.9807 ± 0.0045 | 10 |
| tuned_mlp/original | 0.8704 ± 0.0077 | 0.9762 ± 0.0053 | 20.4000 ± 5.0596 | 0.9832 ± 0.0042 | 10 |
| tuned_mlp/delay_gain | 0.8900 ± 0.0081 | 0.9767 ± 0.0058 | 20.9000 ± 4.9766 | 0.9792 ± 0.0049 | 10 |
| symmetric_net/none | 0.9563 ± 0.0079 | 0.9892 ± 0.0026 | 10.3000 ± 5.0122 | 0.9892 ± 0.0026 | 10 |
| symmetric_net/original | 0.9299 ± 0.0075 | 0.9881 ± 0.0031 | 11.5000 ± 5.5827 | 0.9935 ± 0.0027 | 10 |
| symmetric_net/delay_gain | 0.9499 ± 0.0072 | 0.9882 ± 0.0032 | 12.1000 ± 5.8395 | 0.9905 ± 0.0026 | 10 |

Seeds where the original rule selection raised: none.

## Risk-coverage: accuracy on the most confident cases

| model | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tuned_mlp | 0.9997 | 0.9995 | 0.9988 | 0.9978 | 0.9961 | 0.9943 | 0.9914 | 0.9859 | 0.9773 | 0.9636 | 0.9437 |
| symmetric_net | 1.0000 | 1.0000 | 0.9999 | 0.9998 | 0.9998 | 0.9995 | 0.9993 | 0.9986 | 0.9962 | 0.9905 | 0.9741 |
| hist_gradient_boosting | 0.9999 | 0.9999 | 0.9996 | 0.9993 | 0.9984 | 0.9961 | 0.9916 | 0.9851 | 0.9756 | 0.9611 | 0.9415 |

## Accuracy by |stab| quintile (post hoc; 1 = closest to the stability boundary)

| model | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| tuned_mlp | 0.7617 ± 0.0337 | 0.9645 ± 0.0096 | 0.9932 ± 0.0033 | 0.9990 ± 0.0013 | 1.0000 ± 0.0000 |
| symmetric_net | 0.8750 ± 0.0215 | 0.9965 ± 0.0038 | 0.9990 ± 0.0013 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## Permutation importance of the symmetric net (accuracy drop)

| group | accuracy drop |
|---|---|
| producer_tau | 0.1353 ± 0.0073 |
| producer_g | 0.1080 ± 0.0038 |
| consumer_tau | 0.2809 ± 0.0091 |
| consumer_g | 0.2302 ± 0.0055 |
| consumer_p | 0.0005 ± 0.0016 |
