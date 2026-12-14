# Calculation steps

Hours `x = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`, marks `y = [42, 48, 55, 62, 68, 74, 81, 88]`, `n = 8`.

## Mean and median
- Mean of x = 22.5 / 8 = **2.8125**
- Mean of y = 518 / 8 = **64.75**
- Median of x = (2.5 + 3.0) / 2 = **2.75**
- Median of y = (62 + 68) / 2 = **65**

## Deviations
| x | y | x - mean | y - mean | (x - mean)² | (y - mean)² | product |
|---|---|---|---|---|---|---|
| 1.0 | 42 | -1.8125 | -22.75 | 3.2852 | 517.5625 | 41.2344 |
| 1.5 | 48 | -1.3125 | -16.75 | 1.7227 | 280.5625 | 21.9844 |
| 2.0 | 55 | -0.8125 | -9.75 | 0.6602 | 95.0625 | 7.9219 |
| 2.5 | 62 | -0.3125 | -2.75 | 0.0977 | 7.5625 | 0.8594 |
| 3.0 | 68 | 0.1875 | 3.25 | 0.0352 | 10.5625 | 0.6094 |
| 3.5 | 74 | 0.6875 | 9.25 | 0.4727 | 85.5625 | 6.3594 |
| 4.0 | 81 | 1.1875 | 16.25 | 1.4102 | 264.0625 | 19.2969 |
| 5.0 | 88 | 2.1875 | 23.25 | 4.7852 | 540.5625 | 50.8594 |
| **Sum** | | 0 | 0 | **12.46875** | **1801.5** | **149.125** |

## Variance and standard deviation (x)
- Population variance = 12.46875 / 8 = **1.5586**
- Sample variance = 12.46875 / 7 = **1.7813**
- Population std dev = √1.5586 = **1.2484**
- Sample std dev = √1.7813 = **1.3346**

## Dot product
- Small vectors: [1,2,3] · [4,5,6] = 4 + 10 + 18 = **32**
- x · y = 42 + 72 + 110 + 155 + 204 + 259 + 324 + 440 = **1606**

## Covariance and correlation
- Population covariance = 149.125 / 8 = **18.6406**
- Sample covariance = 149.125 / 7 = **21.3036**
- r = 149.125 / √(12.46875 × 1801.5) = **0.9950**

## Outlier (5.0 -> 25.0)
- Sum = 22.5 + 20 = 42.5, mean = 42.5 / 8 = **5.3125**
- The two middle values are still 2.5 and 3.0, so median = **2.75**

## Gradient descent
Model: `prediction = w·x + b`. Loss: `L = (1/n) Σ (prediction - y)²`.

Gradients: `dL/dw = (2/n) Σ error·x`, `dL/db = (2/n) Σ error`.
Update: `w = w - rate·dL/dw`, `b = b - rate·dL/db`.

First iteration from w = 0, b = 0 (error = -y):
- dL/dw = (2/8)(-1606) = -401.5
- dL/db = (2/8)(-518) = -129.5

| Rate | New w | New b | Loss after step (start 4417.75) |
|---|---|---|---|
| 0.01 | 4.015 | 1.295 | 2821.59 (lower) |
| 0.1 | 40.15 | 12.95 | 4976.72 (higher: overshoot) |
