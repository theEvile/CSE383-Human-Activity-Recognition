# Final Report - Human Activity Recognition (CSE383)

**Run status: PASS**

## Dataset
- Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones (CC BY 4.0)
- Train rows: 7352, test rows: 2947, features: 561
- Dataset SHA-256: `ed17e2629b33d7342034c5155390d248fab9a679dac220c37048ac6dc11a4c9b`
- Official subject-disjoint train/test split preserved.

## Measured results (this run, held-out test set)
All numbers below were computed from this run's actual test-set predictions.
Hyperparameters were tuned with subject-grouped cross-validation on the training set only;
the best model (`SVM_RBF`) was selected by cross-validated macro-F1, not by test results.

| model | accuracy | precision_macro | recall_macro | f1_macro | f1_weighted | cv_f1_macro |
|---|---|---|---|---|---|---|
| SVM_RBF | 0.9552 | 0.9569 | 0.9536 | 0.9546 | 0.9551 | 0.9042 |
| RandomForest | 0.9270 | 0.9279 | 0.9240 | 0.9252 | 0.9269 | 0.8822 |
| KNN | 0.8907 | 0.8997 | 0.8857 | 0.8878 | 0.8899 | 0.8554 |
| DecisionTree | 0.8714 | 0.8716 | 0.8683 | 0.8690 | 0.8709 | 0.8261 |
| Dummy | 0.1822 | 0.0304 | 0.1667 | 0.0514 | 0.0562 | 0.0535 |

## Most frequent confusions - best model (`SVM_RBF`)
| true_activity | predicted_as | count | pct_of_true_class |
|---|---|---|---|
| SITTING | STANDING | 54 | 11.0000 |
| WALKING_DOWNSTAIRS | WALKING_UPSTAIRS | 25 | 5.9500 |
| STANDING | SITTING | 17 | 3.2000 |
| WALKING_UPSTAIRS | WALKING | 15 | 3.1800 |
| WALKING | WALKING_UPSTAIRS | 6 | 1.2100 |
| WALKING_DOWNSTAIRS | WALKING | 6 | 1.4300 |
| WALKING | WALKING_DOWNSTAIRS | 4 | 0.8100 |
| SITTING | LAYING | 2 | 0.4100 |
| WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | 2 | 0.4200 |
| SITTING | WALKING_UPSTAIRS | 1 | 0.2000 |

## Measured vs. external published benchmarks
Everything in this report is measured by this project. No external published benchmark figure is
reproduced or claimed here. Published results for this dataset (see the original paper) used their own
protocols and must not be compared directly with the numbers above without checking the protocol.
