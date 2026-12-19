
## all channels

| target | model | metric 1 (mean ± sd) | metric 2 (mean ± sd) |
|---|---|---|---|
| activity | train_mean | roc_auc 0.5000 ± 0.0000 | pr_auc 0.4567 ± 0.0725 |
| activity | channel_mean | roc_auc 0.6612 ± 0.0146 | pr_auc 0.5979 ± 0.0814 |
| activity | last_value | roc_auc 0.5475 ± 0.0230 | pr_auc 0.4833 ± 0.0791 |
| activity | seasonal_naive | roc_auc 0.5532 ± 0.0132 | pr_auc 0.4860 ± 0.0800 |
| activity | open_po | roc_auc 0.5486 ± 0.0175 | pr_auc 0.4745 ± 0.0801 |
| activity | dlinear | roc_auc 0.7333 ± 0.0163 | pr_auc 0.6789 ± 0.0786 |
| activity | lightgbm | roc_auc 0.7581 ± 0.0140 | pr_auc 0.7108 ± 0.0687 |
| fill_rate | train_mean | mae 0.2314 ± 0.0286 | rmse 0.3149 ± 0.0362 |
| fill_rate | train_median | mae 0.1619 ± 0.0410 | rmse 0.3520 ± 0.0484 |
| fill_rate | channel_mean | mae 0.2203 ± 0.0258 | rmse 0.3111 ± 0.0343 |
| fill_rate | last_value | mae 0.2320 ± 0.0280 | rmse 0.4149 ± 0.0263 |
| fill_rate | seasonal_naive | mae 0.2294 ± 0.0318 | rmse 0.3263 ± 0.0399 |
| fill_rate | open_po | mae 0.2286 ± 0.0297 | rmse 0.3120 ± 0.0357 |
| fill_rate | dlinear | mae 0.1695 ± 0.0200 | rmse 0.2507 ± 0.0176 |
| fill_rate | lightgbm | mae 0.1221 ± 0.0186 | rmse 0.2158 ± 0.0178 |
| lead_time_ratio | train_mean | mae 0.4601 ± 0.0407 | rmse 0.6975 ± 0.0545 |
| lead_time_ratio | train_median | mae 0.4411 ± 0.0519 | rmse 0.7394 ± 0.0643 |
| lead_time_ratio | channel_mean | mae 0.4735 ± 0.0374 | rmse 0.6995 ± 0.0505 |
| lead_time_ratio | last_value | mae 0.5471 ± 0.0455 | rmse 0.8427 ± 0.0479 |
| lead_time_ratio | seasonal_naive | mae 0.4766 ± 0.0414 | rmse 0.7258 ± 0.0507 |
| lead_time_ratio | open_po | mae 0.4325 ± 0.0295 | rmse 0.6699 ± 0.0509 |
| lead_time_ratio | dlinear | mae 0.3906 ± 0.0199 | rmse 0.5885 ± 0.0354 |
| lead_time_ratio | lightgbm | mae 0.3123 ± 0.0229 | rmse 0.4992 ± 0.0309 |
| fill_rate_orderweek | train_mean | mae 0.2339 ± 0.0634 | rmse 0.3181 ± 0.0804 |
| fill_rate_orderweek | train_median | mae 0.1699 ± 0.0923 | rmse 0.3529 ± 0.1044 |
| fill_rate_orderweek | channel_mean | mae 0.2288 ± 0.0553 | rmse 0.3154 ± 0.0728 |
| fill_rate_orderweek | last_value | mae 0.2228 ± 0.0676 | rmse 0.4076 ± 0.0650 |
| fill_rate_orderweek | seasonal_naive | mae 0.2330 ± 0.0683 | rmse 0.3471 ± 0.0828 |
| fill_rate_orderweek | open_po | mae 0.2331 ± 0.0635 | rmse 0.3178 ± 0.0806 |
| fill_rate_orderweek | dlinear | mae 0.2262 ± 0.0739 | rmse 0.3126 ± 0.0754 |
| fill_rate_orderweek | lightgbm | mae 0.2248 ± 0.0722 | rmse 0.3145 ± 0.0756 |
| lead_time_ratio_orderweek | train_mean | mae 0.4416 ± 0.0413 | rmse 0.6655 ± 0.0862 |
| lead_time_ratio_orderweek | train_median | mae 0.4421 ± 0.0681 | rmse 0.7125 ± 0.1048 |
| lead_time_ratio_orderweek | channel_mean | mae 0.4643 ± 0.0338 | rmse 0.6692 ± 0.0763 |
| lead_time_ratio_orderweek | last_value | mae 0.5852 ± 0.0477 | rmse 0.8849 ± 0.0579 |
| lead_time_ratio_orderweek | seasonal_naive | mae 0.4904 ± 0.0598 | rmse 0.7429 ± 0.1029 |
| lead_time_ratio_orderweek | open_po | mae 0.4410 ± 0.0408 | rmse 0.6633 ± 0.0851 |
| lead_time_ratio_orderweek | dlinear | mae 0.4484 ± 0.0694 | rmse 0.6603 ± 0.0826 |
| lead_time_ratio_orderweek | lightgbm | mae 0.4241 ± 0.0467 | rmse 0.6367 ± 0.0751 |

mean evaluated rows per origin: activity=16072, fill_rate=1858, fill_rate_orderweek=1941, lead_time_ratio=1858, lead_time_ratio_orderweek=1941

## open channels

| target | model | metric 1 (mean ± sd) | metric 2 (mean ± sd) |
|---|---|---|---|
| activity | train_mean | roc_auc 0.5000 ± 0.0000 | pr_auc 0.4761 ± 0.0772 |
| activity | channel_mean | roc_auc 0.6291 ± 0.0113 | pr_auc 0.5982 ± 0.0814 |
| activity | last_value | roc_auc 0.5298 ± 0.0237 | pr_auc 0.4921 ± 0.0816 |
| activity | seasonal_naive | roc_auc 0.5319 ± 0.0058 | pr_auc 0.4928 ± 0.0800 |
| activity | open_po | roc_auc 0.5236 ± 0.0156 | pr_auc 0.4775 ± 0.0814 |
| activity | dlinear | roc_auc 0.7065 ± 0.0147 | pr_auc 0.6739 ± 0.0810 |
| activity | lightgbm | roc_auc 0.7342 ± 0.0124 | pr_auc 0.7058 ± 0.0720 |
| fill_rate | train_mean | mae 0.2351 ± 0.0287 | rmse 0.3197 ± 0.0358 |
| fill_rate | train_median | mae 0.1673 ± 0.0412 | rmse 0.3583 ± 0.0479 |
| fill_rate | channel_mean | mae 0.2234 ± 0.0262 | rmse 0.3155 ± 0.0343 |
| fill_rate | last_value | mae 0.2363 ± 0.0276 | rmse 0.4191 ± 0.0258 |
| fill_rate | seasonal_naive | mae 0.2329 ± 0.0313 | rmse 0.3309 ± 0.0389 |
| fill_rate | open_po | mae 0.2357 ± 0.0287 | rmse 0.3170 ± 0.0350 |
| fill_rate | dlinear | mae 0.1720 ± 0.0194 | rmse 0.2524 ± 0.0167 |
| fill_rate | lightgbm | mae 0.1223 ± 0.0177 | rmse 0.2155 ± 0.0170 |
| lead_time_ratio | train_mean | mae 0.4661 ± 0.0429 | rmse 0.7130 ± 0.0578 |
| lead_time_ratio | train_median | mae 0.4555 ± 0.0547 | rmse 0.7610 ± 0.0671 |
| lead_time_ratio | channel_mean | mae 0.4793 ± 0.0393 | rmse 0.7140 ± 0.0535 |
| lead_time_ratio | last_value | mae 0.5581 ± 0.0449 | rmse 0.8564 ± 0.0494 |
| lead_time_ratio | seasonal_naive | mae 0.4839 ± 0.0435 | rmse 0.7422 ± 0.0544 |
| lead_time_ratio | open_po | mae 0.4504 ± 0.0321 | rmse 0.6899 ± 0.0536 |
| lead_time_ratio | dlinear | mae 0.4018 ± 0.0227 | rmse 0.6037 ± 0.0382 |
| lead_time_ratio | lightgbm | mae 0.3233 ± 0.0245 | rmse 0.5134 ± 0.0331 |
| fill_rate_orderweek | train_mean | mae 0.2351 ± 0.0636 | rmse 0.3196 ± 0.0802 |
| fill_rate_orderweek | train_median | mae 0.1715 ± 0.0925 | rmse 0.3549 ± 0.1039 |
| fill_rate_orderweek | channel_mean | mae 0.2293 ± 0.0552 | rmse 0.3168 ± 0.0726 |
| fill_rate_orderweek | last_value | mae 0.2277 ± 0.0660 | rmse 0.4127 ± 0.0628 |
| fill_rate_orderweek | seasonal_naive | mae 0.2345 ± 0.0680 | rmse 0.3494 ± 0.0820 |
| fill_rate_orderweek | open_po | mae 0.2349 ± 0.0633 | rmse 0.3192 ± 0.0800 |
| fill_rate_orderweek | dlinear | mae 0.2275 ± 0.0733 | rmse 0.3142 ± 0.0750 |
| fill_rate_orderweek | lightgbm | mae 0.2263 ± 0.0716 | rmse 0.3159 ± 0.0750 |
| lead_time_ratio_orderweek | train_mean | mae 0.4454 ± 0.0411 | rmse 0.6729 ± 0.0865 |
| lead_time_ratio_orderweek | train_median | mae 0.4477 ± 0.0669 | rmse 0.7213 ± 0.1043 |
| lead_time_ratio_orderweek | channel_mean | mae 0.4683 ± 0.0339 | rmse 0.6762 ± 0.0769 |
| lead_time_ratio_orderweek | last_value | mae 0.5924 ± 0.0451 | rmse 0.8948 ± 0.0552 |
| lead_time_ratio_orderweek | seasonal_naive | mae 0.4948 ± 0.0592 | rmse 0.7507 ± 0.1030 |
| lead_time_ratio_orderweek | open_po | mae 0.4462 ± 0.0393 | rmse 0.6699 ± 0.0844 |
| lead_time_ratio_orderweek | dlinear | mae 0.4526 ± 0.0681 | rmse 0.6659 ± 0.0817 |
| lead_time_ratio_orderweek | lightgbm | mae 0.4284 ± 0.0441 | rmse 0.6421 ± 0.0735 |

mean evaluated rows per origin: activity=13309, fill_rate=1741, fill_rate_orderweek=1762, lead_time_ratio=1741, lead_time_ratio_orderweek=1762

## live channels

| target | model | metric 1 (mean ± sd) | metric 2 (mean ± sd) |
|---|---|---|---|
| activity | train_mean | roc_auc 0.5000 ± 0.0000 | pr_auc 0.4841 ± 0.0831 |
| activity | channel_mean | roc_auc 0.6135 ± 0.0090 | pr_auc 0.6013 ± 0.0848 |
| activity | last_value | roc_auc 0.5099 ± 0.0227 | pr_auc 0.4894 ± 0.0852 |
| activity | seasonal_naive | roc_auc 0.5207 ± 0.0044 | pr_auc 0.4947 ± 0.0837 |
| activity | open_po | roc_auc 0.4860 ± 0.0050 | pr_auc 0.4671 ± 0.0824 |
| activity | dlinear | roc_auc 0.6812 ± 0.0103 | pr_auc 0.6574 ± 0.0834 |
| activity | lightgbm | roc_auc 0.7138 ± 0.0094 | pr_auc 0.6901 ± 0.0762 |
| fill_rate | train_mean | mae 0.2434 ± 0.0297 | rmse 0.3304 ± 0.0363 |
| fill_rate | train_median | mae 0.1804 ± 0.0429 | rmse 0.3726 ± 0.0483 |
| fill_rate | channel_mean | mae 0.2324 ± 0.0270 | rmse 0.3257 ± 0.0349 |
| fill_rate | last_value | mae 0.2523 ± 0.0268 | rmse 0.4336 ± 0.0244 |
| fill_rate | seasonal_naive | mae 0.2413 ± 0.0316 | rmse 0.3412 ± 0.0382 |
| fill_rate | open_po | mae 0.2508 ± 0.0282 | rmse 0.3278 ± 0.0346 |
| fill_rate | dlinear | mae 0.1724 ± 0.0196 | rmse 0.2534 ± 0.0155 |
| fill_rate | lightgbm | mae 0.1201 ± 0.0163 | rmse 0.2112 ± 0.0141 |
| lead_time_ratio | train_mean | mae 0.4752 ± 0.0544 | rmse 0.7226 ± 0.0715 |
| lead_time_ratio | train_median | mae 0.4862 ± 0.0703 | rmse 0.7855 ± 0.0817 |
| lead_time_ratio | channel_mean | mae 0.4840 ± 0.0497 | rmse 0.7196 ± 0.0663 |
| lead_time_ratio | last_value | mae 0.5801 ± 0.0440 | rmse 0.8717 ± 0.0478 |
| lead_time_ratio | seasonal_naive | mae 0.4945 ± 0.0550 | rmse 0.7513 ± 0.0688 |
| lead_time_ratio | open_po | mae 0.4830 ± 0.0440 | rmse 0.7033 ± 0.0654 |
| lead_time_ratio | dlinear | mae 0.4067 ± 0.0290 | rmse 0.5991 ± 0.0454 |
| lead_time_ratio | lightgbm | mae 0.3367 ± 0.0298 | rmse 0.5182 ± 0.0362 |
| fill_rate_orderweek | train_mean | mae 0.2374 ± 0.0631 | rmse 0.3231 ± 0.0797 |
| fill_rate_orderweek | train_median | mae 0.1756 ± 0.0916 | rmse 0.3597 ± 0.1028 |
| fill_rate_orderweek | channel_mean | mae 0.2316 ± 0.0546 | rmse 0.3198 ± 0.0724 |
| fill_rate_orderweek | last_value | mae 0.2393 ± 0.0618 | rmse 0.4239 ± 0.0579 |
| fill_rate_orderweek | seasonal_naive | mae 0.2367 ± 0.0676 | rmse 0.3525 ± 0.0818 |
| fill_rate_orderweek | open_po | mae 0.2396 ± 0.0618 | rmse 0.3223 ± 0.0783 |
| fill_rate_orderweek | dlinear | mae 0.2316 ± 0.0717 | rmse 0.3169 ± 0.0738 |
| fill_rate_orderweek | lightgbm | mae 0.2300 ± 0.0702 | rmse 0.3185 ± 0.0731 |
| lead_time_ratio_orderweek | train_mean | mae 0.4577 ± 0.0432 | rmse 0.6945 ± 0.0925 |
| lead_time_ratio_orderweek | train_median | mae 0.4635 ± 0.0687 | rmse 0.7459 ± 0.1094 |
| lead_time_ratio_orderweek | channel_mean | mae 0.4778 ± 0.0370 | rmse 0.6957 ± 0.0835 |
| lead_time_ratio_orderweek | last_value | mae 0.6117 ± 0.0423 | rmse 0.9243 ± 0.0568 |
| lead_time_ratio_orderweek | seasonal_naive | mae 0.5063 ± 0.0581 | rmse 0.7680 ± 0.1024 |
| lead_time_ratio_orderweek | open_po | mae 0.4616 ± 0.0389 | rmse 0.6897 ± 0.0884 |
| lead_time_ratio_orderweek | dlinear | mae 0.4642 ± 0.0677 | rmse 0.6837 ± 0.0872 |
| lead_time_ratio_orderweek | lightgbm | mae 0.4401 ± 0.0423 | rmse 0.6592 ± 0.0783 |

mean evaluated rows per origin: activity=9093, fill_rate=1467, fill_rate_orderweek=1412, lead_time_ratio=1467, lead_time_ratio_orderweek=1412