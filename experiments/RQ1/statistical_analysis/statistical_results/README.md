# RQ1 statistical analysis

Bootstrap replicates: 10,000.
The bootstrap unit is one complete user_index sequence. Positive and negative classes are resampled separately within each API set.
The reported interval is the percentile 95% interval for the macro-average across the eight API sets.
The exact paired permutation test uses the eight API-set metric differences and Holm correction across the five baseline configurations.
Its scope is the evaluated functional modules in Humhub and Memos. It is not a cross-project inference.

## Sequence counts

| api_set | violation_n | violation_negative | violation_positive | exploit_n | exploit_negative | exploit_positive |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 500 | 450 | 50 | 70 | 50 | 20 |
| 2 | 500 | 450 | 50 | 70 | 50 | 20 |
| 3 | 500 | 450 | 50 | 70 | 50 | 20 |
| 4 | 500 | 450 | 50 | 70 | 50 | 20 |
| 5 | 500 | 450 | 50 | 70 | 50 | 20 |
| 6 | 500 | 450 | 50 | 70 | 50 | 20 |
| 7 | 210 | 150 | 60 | 70 | 50 | 20 |
| 8 | 500 | 450 | 50 | 70 | 50 | 20 |

## Macro-average bootstrap intervals

| task | method | P_point | P_low | P_high | R_point | R_low | R_high | F1_point | F1_low | F1_high | MCC_point | MCC_low | MCC_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Malicious | IVD-HTTP | 0.1814 | 0.1667 | 0.1979 | 0.6250 | 0.5975 | 0.6525 | 0.2626 | 0.2449 | 0.2812 | 0.1159 | 0.0942 | 0.1387 |
| Malicious | LogAnomaly | 0.6684 | 0.6332 | 0.7089 | 0.5812 | 0.5345 | 0.6264 | 0.6043 | 0.5640 | 0.6412 | 0.5692 | 0.5285 | 0.6086 |
| Malicious | BRM | 0.3050 | 0.2693 | 0.3437 | 0.2933 | 0.2517 | 0.3354 | 0.2986 | 0.2610 | 0.3351 | 0.2063 | 0.1656 | 0.2480 |
| Malicious | BACAD-R | 0.7084 | 0.6899 | 0.7238 | 0.6725 | 0.6325 | 0.7125 | 0.5718 | 0.5350 | 0.6037 | 0.5029 | 0.4673 | 0.5327 |
| Malicious | BACAD-S | 0.6863 | 0.6537 | 0.7149 | 0.5050 | 0.4675 | 0.5450 | 0.4438 | 0.4033 | 0.4811 | 0.3982 | 0.3588 | 0.4324 |
| Malicious | BacAlarm | 0.9468 | 0.9310 | 0.9639 | 0.7454 | 0.7058 | 0.7833 | 0.8155 | 0.7820 | 0.8445 | 0.8099 | 0.7801 | 0.8376 |
| Exploited | IVD-HTTP | 0.3886 | 0.3403 | 0.4422 | 0.6687 | 0.6250 | 0.7063 | 0.4503 | 0.4105 | 0.4895 | 0.1587 | 0.0991 | 0.2190 |
| Exploited | LogAnomaly | 0.9167 | 0.8363 | 0.9844 | 0.3229 | 0.2458 | 0.4021 | 0.4757 | 0.3754 | 0.5520 | 0.4713 | 0.3861 | 0.5425 |
| Exploited | BRM | 0.3000 | 0.2778 | 0.3238 | 0.7500 | 0.6937 | 0.8063 | 0.4286 | 0.3976 | 0.4599 | 0.0500 | -0.0185 | 0.1181 |
| Exploited | BACAD-R | 0.9112 | 0.9107 | 0.9123 | 0.5750 | 0.5125 | 0.6375 | 0.6198 | 0.5470 | 0.6768 | 0.5743 | 0.5131 | 0.6221 |
| Exploited | BACAD-S | 0.6629 | 0.4118 | 0.6647 | 0.3375 | 0.3000 | 0.3812 | 0.3263 | 0.2718 | 0.3731 | 0.3141 | 0.2470 | 0.3538 |
| Exploited | BacAlarm | 0.9783 | 0.9630 | 0.9940 | 0.7438 | 0.6813 | 0.8000 | 0.8290 | 0.7742 | 0.8713 | 0.8035 | 0.7547 | 0.8475 |

## Exact paired permutation results

| task | metric | baseline | mean_difference | median_difference | wins | ties | losses | exact_p | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Malicious | F1 | IVD-HTTP | 0.552854 | 0.534920 | 8 | 0 | 0 | 0.007812 | 0.039062 |
| Malicious | F1 | LogAnomaly | 0.211192 | 0.311108 | 7 | 0 | 1 | 0.039062 | 0.062500 |
| Malicious | F1 | BRM | 0.516828 | 0.508140 | 8 | 0 | 0 | 0.007812 | 0.039062 |
| Malicious | F1 | BACAD-R | 0.243624 | 0.272742 | 7 | 0 | 1 | 0.031250 | 0.062500 |
| Malicious | F1 | BACAD-S | 0.371652 | 0.396293 | 7 | 0 | 1 | 0.015625 | 0.046875 |
| Malicious | MCC | IVD-HTTP | 0.693953 | 0.697540 | 8 | 0 | 0 | 0.007812 | 0.039062 |
| Malicious | MCC | LogAnomaly | 0.240748 | 0.292262 | 7 | 0 | 1 | 0.031250 | 0.062500 |
| Malicious | MCC | BRM | 0.603585 | 0.607524 | 8 | 0 | 0 | 0.007812 | 0.039062 |
| Malicious | MCC | BACAD-R | 0.307037 | 0.289444 | 7 | 0 | 1 | 0.031250 | 0.062500 |
| Malicious | MCC | BACAD-S | 0.411682 | 0.406351 | 7 | 0 | 1 | 0.015625 | 0.046875 |
| Exploited | F1 | IVD-HTTP | 0.378709 | 0.425987 | 7 | 0 | 1 | 0.015625 | 0.046875 |
| Exploited | F1 | LogAnomaly | 0.353248 | 0.341422 | 8 | 0 | 0 | 0.007812 | 0.039062 |
| Exploited | F1 | BRM | 0.400409 | 0.384029 | 8 | 0 | 0 | 0.007812 | 0.039062 |
| Exploited | F1 | BACAD-R | 0.209135 | 0.174349 | 6 | 0 | 2 | 0.078125 | 0.078125 |
| Exploited | F1 | BACAD-S | 0.502730 | 0.583791 | 7 | 0 | 1 | 0.023438 | 0.046875 |
| Exploited | MCC | IVD-HTTP | 0.644780 | 0.831247 | 7 | 0 | 1 | 0.015625 | 0.046875 |
| Exploited | MCC | LogAnomaly | 0.332136 | 0.312909 | 8 | 0 | 0 | 0.007812 | 0.039062 |
| Exploited | MCC | BRM | 0.753467 | 0.652136 | 8 | 0 | 0 | 0.007812 | 0.039062 |
| Exploited | MCC | BACAD-R | 0.229204 | 0.165751 | 6 | 0 | 2 | 0.085938 | 0.085938 |
| Exploited | MCC | BACAD-S | 0.489387 | 0.604960 | 7 | 0 | 1 | 0.023438 | 0.046875 |
