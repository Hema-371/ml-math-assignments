# Week 02: Study-time Statistics

Descriptive statistics, dot product, covariance, correlation and gradient descent on eight days of study data.

## Files
| File | Purpose |
|---|---|
| `study_time_stats.py` | Runnable script |
| `calculations.md` | Calculation steps |
| `outputs/output.txt` | Actual output of the script |
| `outputs/loss_vs_iteration.png` | Loss against iteration plot |
| `requirements.txt` | Dependency |

## How to run
Tested with Python 3.13.

```bash
pip install -r requirements.txt
python study_time_stats.py
```

The script prints the results and saves the plot to `outputs/`.

## Data provenance
Self-created synthetic sample of 8 paired observations (daily study hours and quiz marks). It does not describe real students.

- Study hours: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- Quiz marks: `[42, 48, 55, 62, 68, 74, 81, 88]`

## Variance convention
Population variance divides by `n`; sample variance divides by `n - 1`. Both are reported. Correlation uses population covariance and population standard deviations.

## Results
| Measure (study hours) | Original | Outlier (5.0 -> 25.0) |
|---|---|---|
| Mean | 2.8125 | 5.3125 |
| Median | 2.75 | 2.75 |
| Population variance | 1.5586 | 56.2461 |
| Sample variance | 1.7813 | 64.2813 |
| Population std dev | 1.2484 | 7.4997 |
| Correlation with marks | 0.9950 | 0.6821 |

![Loss against iteration](outputs/loss_vs_iteration.png)

## Observations
1. **Outlier.** Changing one value from 5.0 to 25.0 raised the mean by 2.5 hours and made the population variance about 36 times larger. The median did not change, because it depends only on the middle of the sorted list. Correlation fell from 0.9950 to 0.6821, since that point no longer follows the straight-line pattern of the others. In real data I would check whether 25 hours is a recording error (a day has only 24 hours, so here it is impossible) before deciding what to do with it.
2. **Learning rate 0.1 diverges.** The loss grew from 4417.75 to about 9.7e8 in 100 iterations. Each step overshoots the minimum by more than the previous one. For this data the largest stable rate is about 0.097, so 0.1 is just above the limit.
3. **Learning rate 0.01 converges, but slowly.** After 100 iterations the loss is 59.42, while the exact least-squares loss is 2.25. It takes about 2000 iterations to get close, because the hours are not centred and the intercept is learned slowly.
4. **Constant vector.** `[5, 5, 5, 5, 5, 5, 5, 5]` has zero standard deviation, so correlation would divide by zero. The function returns `None` and the output says "undefined".

## Note on correlation
A correlation of 0.995 shows a strong linear association in this synthetic sample. It does not show that studying more causes higher marks. Prior knowledge, sleep or quiz difficulty could also matter.
