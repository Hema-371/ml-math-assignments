# Week 03: Supervised Prediction Comparison

Compares models for classification (wine dataset) and regression (diabetes teaching data plus a small synthetic dataset), each chosen on development data and then checked once on held-out rows.

## Files
| File | Purpose |
|---|---|
| `supervised_comparison.py` | Runnable script (everything in one file) |
| `outputs/output.txt` | Actual output of the script |
| `outputs/synthetic_regression.png` | Linear vs polynomial fit on the synthetic data |
| `requirements.txt` | Dependencies |

## How to run
Tested with Python 3.13.

```bash
pip install -r requirements.txt
python supervised_comparison.py
```

All random choices use `random_state=42`, so the numbers below are reproducible.

## Data provenance
- **Wine:** built-in scikit-learn dataset (`load_wine`), 178 rows, 13 chemical measurements.
- **Diabetes:** built-in scikit-learn teaching dataset (`load_diabetes`), 442 rows, 10 features.
- **Synthetic:** self-created 15-row sample generated in the script, `y = 2x + 5 + random noise`.

## Feature and target definitions
| Task | Features | Target | Output type |
|---|---|---|---|
| Classification (wine) | 13 chemical measurements (alcohol, flavanoids, etc.) | Grape cultivar: `class_0`, `class_1` or `class_2` | Category |
| Regression (diabetes) | age, sex, bmi, bp, s1-s6 (already standardised) | Disease progression one year after baseline | Number |
| Regression (synthetic) | `x` | `y` | Number |

**Why the output types differ.** A regression target is a quantity on a continuous scale (a progression score of 137.9 is meaningful and 140 is "a bit more"), so the model outputs a number. A classification target is a label with no order or distance between values, so the model outputs one of a fixed set of categories. Predicting "class 1.5" for wine would mean nothing.

## Method
1. A held-out test set (25%) is split off first and used once, after the model is chosen.
2. Models are compared with 5-fold cross-validation on the remaining development data.
3. Scaling is inside a pipeline, so each fold fits the scaler only on its own training rows (no leakage).
4. The classification split is stratified so each cultivar keeps its share.

## Results

### Classification (wine, 133 development rows, 45 held-out rows)
| Model | CV accuracy |
|---|---|
| Baseline (most frequent class) | 0.3986 |
| Logistic regression | 0.9849 |
| KNN (k=5) | 0.9550 |
| **SVM (RBF)** | **0.9923** |

The SVM was selected. **Held-out accuracy: 0.9778** (44 of 45 correct; one class_2 row was predicted as class_1).

### Regression (diabetes, 331 development rows, 111 held-out rows)
| Model | CV R² | CV MAE |
|---|---|---|
| Dummy (predicts mean) | -0.0353 | 66.58 |
| **Linear regression** | **0.4494** | **45.59** |
| Polynomial degree 2 | 0.3032 | 50.07 |
| Polynomial degree 3 | -6405.35 | 2148.09 |

Linear regression was selected. **Held-out R² = 0.4849, MAE = 41.55.**

### Regression (synthetic, 10 development rows, 5 held-out rows)
| Model | Train R² | Test R² |
|---|---|---|
| Dummy | 0.0000 | -0.0326 |
| Linear | 0.9627 | 0.9683 |
| Polynomial degree 5 | 0.9785 | 0.6370 |

![Synthetic regression](outputs/synthetic_regression.png)

## Key observations
1. **Scaling matters for KNN.** Without scaling, KNN's CV accuracy was 0.6769; with scaling it was 0.9550. Wine features have very different ranges (for example proline is in the hundreds, hue is near 1), so the large ones dominate the distance calculation.
2. **More complex is not better (overfitting).** On the diabetes data the degree-3 polynomial reached train R² = 0.9093 but test R² = -38.53, far worse than the dummy model. With 331 rows and 286 polynomial terms it memorised noise. The degree-5 polynomial on the synthetic data shows the same pattern at small scale: higher train R² (0.9785 vs 0.9627) but much lower test R² (0.6370 vs 0.9683), and the plot shows it swinging below zero near x = 0.
3. **The dummy baseline gives a reference point.** A negative R² means the model is worse than always predicting the average. Linear regression's R² of about 0.45 is a real improvement but still leaves much of the variation unexplained.

## Limits
- The wine data has only 178 rows and three well-separated classes, so 98% accuracy is probably an easy case. The test set has 45 rows, so one mistake changes accuracy by about 2 points.
- Models used default settings (SVM, KNN k=5) with no tuning. Other settings could change the ranking.
- The synthetic dataset has 15 rows and a test set of 5, so its results are noisy.
- These numbers describe these datasets only. They say nothing about how the models would perform on a different real deployment, such as other wine producers or patients.
- Prediction is not causation: the models find patterns, not reasons.
