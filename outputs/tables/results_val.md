**Supplementary - validation set (used for design and selection)**

| System | Decided / total | Coverage | Acc. decided | Recall* | Reviews | Unstable reviewed | Unstable missed | False alarms |
|---|---|---|---|---|---|---|---|---|
| Baseline MLP | 2000/2000 | 100.0% | 0.832 | 0.896 | 0 | 0 | 133 | 204 |
| Expert system | 550/2000 | 27.5% | 0.911 | 0.253 | 1450 | 916 | 37 | 12 |
| Baseline hybrid | 1031/2000 | 51.5% | 0.933 | 0.555 | 969 | 539 | 29 | 40 |
| Tuned MLP | 2000/2000 | 100.0% | 0.950 | 0.966 | 0 | 0 | 43 | 58 |
| Tuned hybrid | 1733/2000 | 86.7% | 0.984 | 0.878 | 267 | 142 | 14 | 13 |

N = 2000 cases, 1276 actually unstable. Recall* = unstable accepted as unstable / 1276; reviewed unstable cases stay in the denominator.
