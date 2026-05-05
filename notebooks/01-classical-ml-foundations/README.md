# Module 1: Classical ML Foundations

## Overview

This module is part of the larger **Deep Learning Systems Portfolio**. It focuses on Polynomial linear regression, ridge regression, k-fold cross-validation, logistic regression, gradient descent.

## Tools

Python, NumPy, scikit-learn-style workflows

## Key Implementation

- `poly_transform`
- `lin_reg_obj`
- `lin_reg_fit`
- `get_rmse`
- `ridge_reg_fit`
- `k_val_ind`
- `k_fold_cv`
- `initialize`
- `sigmoid`
- `logistic_loss`
- `grad_fn`
- `model_fit`
- `model_predict`


## Result / Evidence

Regression and classification pipeline implemented from scratch; note: the uploaded notebook still contains one stale error output and should be rerun before public release.

## What This Demonstrates

- Understanding of regression and classification objectives
- Ability to implement feature engineering and closed-form optimization
- Ability to use regularization and cross-validation to improve generalization
- Foundation for later neural-network loss functions and gradient-based learning

## Interview Talking Points

- Why can polynomial features make a linear model fit nonlinear data?
- How does ridge regression reduce overfitting?
- Why should lambda be selected with cross-validation rather than training error?
- Why does logistic regression use sigmoid and binary cross-entropy?
- What changes when optimization uses gradient descent instead of a closed-form solution?

## Suggested Interview Summary

> I implemented classical ML models from scratch, including polynomial linear regression, ridge regression with cross-validation, and logistic regression with gradient descent. This gave me the foundation to understand loss functions, regularization, and optimization before moving into neural networks.
