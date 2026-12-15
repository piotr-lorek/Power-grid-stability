**Table 1 - test set (headline)**

| System | Decided / total | Coverage | Acc. decided | Recall* | Reviews | Unstable reviewed | Unstable missed | False alarms |
|---|---|---|---|---|---|---|---|---|
| Baseline MLP | 2000/2000 | 100.0% | 0.829 | 0.884 | 0 | 0 | 148 | 195 |
| Expert system | 598/2000 | 29.9% | 0.885 | 0.263 | 1402 | 886 | 55 | 14 |
| Baseline hybrid | 1111/2000 | 55.5% | 0.915 | 0.577 | 889 | 488 | 52 | 42 |
| Tuned MLP | 2000/2000 | 100.0% | 0.948 | 0.952 | 0 | 0 | 61 | 44 |
| Tuned hybrid | 1746/2000 | 87.3% | 0.977 | 0.871 | 254 | 138 | 26 | 14 |

N = 2000 cases, 1276 actually unstable. Recall* = unstable accepted as unstable / 1276; reviewed unstable cases stay in the denominator.
