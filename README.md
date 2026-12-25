# Week 04: Evaluation and Decision Trees

Decision trees on the wine dataset: depth comparison, overfitting check, a small grid search on development folds, a single held-out test evaluation, and regression metrics on a small numeric example.

## Files
| File | Purpose |
|---|---|
| `tree_evaluation.py` | Runnable script |
| `outputs/output.txt` | Actual output of the script |
| `outputs/confusion_matrix.png` | Held-out confusion matrix |
| `outputs/selected_tree.png` | The selected decision tree |
| `requirements.txt` | Dependencies |

## How to run
Tested with Python 3.13.

```bash
pip install -r requirements.txt
python tree_evaluation.py
```

All random choices use `random_state=42`, so results are reproducible.

## Data provenance
- **Wine:** built-in scikit-learn dataset (`load_wine`), 178 rows, 13 chemical measurements, 3 cultivars (`class_0`, `class_1`, `class_2`).
- **Regression example:** self-created 5-value list written in the script.

## Split strategy and settings
- Stratified 75/25 split (`train_test_split`, `stratify=y`): **133 development rows, 45 held-out test rows**. Class counts are development `[44, 53, 36]` and test `[15, 18, 12]`, so each class keeps its share.
- Development data is compared with `StratifiedKFold(5, shuffle=True, random_state=42)`.
- Model: `DecisionTreeClassifier(random_state=42)`. No scaling is used, because trees split on thresholds and are not affected by feature scale.
- Scoring metric for selection: macro F1 (average of the per-class F1 scores, so every class counts equally).

## Results

### 1. Depth comparison (5-fold CV on development rows)
| max_depth | Macro F1 (mean ± std) |
|---|---|
| 1 | 0.5019 ± 0.0398 |
| 3 | 0.9130 ± 0.0531 |
| 5 | 0.9052 ± 0.0537 |

### 2. Shallow vs unrestricted tree
| Tree | Train accuracy | Validation accuracy |
|---|---|---|
| Shallow (depth 1) | 0.6692 | 0.6393 |
| Unrestricted | 1.0000 | 0.9026 |

### 3. Grid search (`max_depth` in 1-5 and None, `min_samples_leaf` in 1, 3, 5, 10; development folds only)
Top candidates were all very close (macro F1 0.9121 to 0.9130). **Selected: `max_depth=3, min_samples_leaf=1`** (CV macro F1 0.9130).

### 4. Held-out test (used once, after selection)
- **Accuracy 0.9556, macro F1 0.9565** (43 of 45 correct)

Confusion matrix (rows = true class, columns = predicted class):

| | pred class_0 | pred class_1 | pred class_2 |
|---|---|---|---|
| **true class_0** | 14 | 1 | 0 |
| **true class_1** | 0 | 18 | 0 |
| **true class_2** | 0 | 1 | 11 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| class_0 | 1.0000 | 0.9333 | 0.9655 | 15 |
| class_1 | 0.9000 | 1.0000 | 0.9474 | 18 |
| class_2 | 1.0000 | 0.9167 | 0.9565 | 12 |

![Confusion matrix](outputs/confusion_matrix.png)
![Selected tree](outputs/selected_tree.png)

### 5. Regression metrics (small numeric example)
Actual `[3, 5, 7, 9, 11]`, predicted `[2.5, 5.5, 6, 10, 11]`, errors `[-0.5, 0.5, -1, 1, 0]`.

| Metric | Value | Meaning |
|---|---|---|
| MAE | 0.6000 | Average size of the error, in the target's own units |
| MSE | 0.5000 | Average squared error |
| RMSE | 0.7071 | Square root of MSE, back in the target's units |
| R² | 0.9375 | Share of the variation in the target explained |

If one prediction is changed from 11 to 21, MAE rises from 0.60 to 2.60 but RMSE rises from 0.71 to 4.53, so RMSE punishes one large miss much more than MAE does.

## The mistakes (class errors)
Two of the 45 test rows were wrong, and both were predicted as `class_1`:
- **A class_0 wine predicted as class_1 (test row 28).** It has colour intensity 3.70, just under the tree's first split at 3.82. The tree sends low-colour wines down a branch that mostly contains class_1, and never looks at proline on that branch. This wine's proline is 1020, which is typical of class_0.
- **A class_2 wine predicted as class_1 (test row 38).** It has low flavanoids (0.58), which points to class_2, but its alcalinity of ash is 17.5, just under the threshold of 17.65 that separates class_1 from class_2. A difference of 0.15 decided the label.

Both rows lie close to a split threshold, which is typical for trees: a single hard cut-off makes borderline cases flip.

## Why the final test set is not a tuning dataset
Every choice (depth, leaf size) was made using only the development folds. If we picked settings by looking at test scores, the test set would stop being unseen data: the chosen settings would be tuned to its particular rows, and the reported score would be optimistic. Keeping the test set untouched until one final evaluation gives an honest estimate of how the selected tree handles new rows from the same source.

## Key observations
1. **Depth 1 underfits.** One split cannot separate three classes (macro F1 about 0.50).
2. **Unrestricted trees overfit.** Training accuracy is 1.0000, but validation accuracy is 0.9026, which is lower than the selected depth-3 tree.
3. **Small differences are noise.** Depth 3 (0.9130) and depth 5 (0.9052) differ by less than one standard deviation (about 0.05), so the grid search choice among near-ties is not strongly supported. The test macro F1 (0.9565) is also higher than the CV score, probably by chance on only 45 rows, since one mistake changes accuracy by about 2 points.

## Limits
- The wine dataset is small and the test set has only 45 rows, so the scores are rough estimates.
- Results describe this dataset only and say nothing about performance on other wines or any real deployment.
- The regression example has 5 invented values and is only for showing how the metrics work.
- A constant target makes R² undefined; scikit-learn returns 1.0 for a perfect fit and 0.0 otherwise, and the number should not be interpreted.
