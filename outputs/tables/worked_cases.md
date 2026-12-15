## Worked cases (test set, selected from the baseline hybrid)

### Case A - agreement

Selection: agree, correct, R1 fired (521 correct agreements, 203 with R1).

```
row_id: 16        true label: 1 (unstable)
inputs (original units): tau1=4.952 tau2=8.089 tau3=8.883 tau4=5.695 p2=-1.681 p3=-1.877 p4=-1.509 g1=0.306 g2=0.308 g3=0.890 g4=0.879 tau_c_mean=7.556 tau_c_max=8.883 g_c_mean=0.692 g_c_max=0.890
thresholds: tau_c_mean: low<=4.5202, high>=5.9851 s; g_c_mean: low<=0.4525, high>=0.5969 s^-1; tau1: low<=3.6804, high>=6.8488 s
facts:  CONSUMERS_SLOW=True, CONSUMERS_FAST=False, CONSUMERS_SENSITIVE=True, CONSUMERS_INSENSITIVE=False, PRODUCER_SLOW=False, PRODUCER_FAST=False
fired rules: R1 → 1        conflict: none        expert: 1
MLP (baseline): p=0.9541 → 1
hybrid (baseline): accept (agree) → final 1        correct: yes
MLP (tuned):    p=1.0000 → 1
hybrid (tuned):    accept (agree) → final 1        correct: yes
```

### Case B - disagreement

Selection: disagree, MLP most confident (disagree: 12, expert-uncertain + MLP unsure: 877).

```
row_id: 8896        true label: 1 (unstable)
inputs (original units): tau1=9.708 tau2=3.280 tau3=2.356 tau4=7.480 p2=-1.784 p3=-0.983 p4=-1.008 g1=0.915 g2=0.741 g3=0.066 g4=0.380 tau_c_mean=4.372 tau_c_max=7.480 g_c_mean=0.396 g_c_max=0.741
thresholds: tau_c_mean: low<=4.5202, high>=5.9851 s; g_c_mean: low<=0.4525, high>=0.5969 s^-1; tau1: low<=3.6804, high>=6.8488 s
facts:  CONSUMERS_SLOW=False, CONSUMERS_FAST=True, CONSUMERS_SENSITIVE=False, CONSUMERS_INSENSITIVE=True, PRODUCER_SLOW=True, PRODUCER_FAST=False
fired rules: R2 → 0        conflict: none        expert: 0
MLP (baseline): p=0.7598 → 1
hybrid (baseline): review (disagree) → final review        correct: review (no decision)
MLP (tuned):    p=1.0000 → 1
hybrid (tuned):    review (disagree) → final review        correct: review (no decision)
```
