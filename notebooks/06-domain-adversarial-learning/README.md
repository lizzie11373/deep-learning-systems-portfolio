# Module 6: Domain-Adversarial Neural Network

## Overview

This module is part of the larger **Deep Learning Systems Portfolio**. It focuses on Feature extractor, label classifier, domain classifier, gradient reversal, source-to-target transfer.

## Tools

Python, PyTorch, DANN, domain adaptation

## Key Implementation

- `FeatureExtractor`
- `LabelClassifier`
- `GradReverse`
- `DomainClassifier`
- `calc_clf_logits`
- `src_clf_loss`
- `evaluate_model`
- `adjust_lambda`
- `domain_clf_loss`


## Result / Evidence

Source-only model: source test 94.11%, target test 57.17%. With DANN: source test 85.90%, target test 62.09%, improving target-domain generalization by 4.92 percentage points.

## What This Demonstrates

- Understanding of domain shift and source-to-target generalization
- Ability to implement a domain-adversarial neural network architecture
- Ability to use gradient reversal to encourage domain-invariant features
- Ability to interpret a trade-off where source accuracy decreases while target accuracy improves

## Interview Talking Points

- What problem does domain adaptation solve?
- What are source domain and target domain?
- How does a gradient reversal layer work?
- Why is a confused domain classifier useful?
- Why can source accuracy drop while target accuracy improves?

## Suggested Interview Summary

> I implemented a domain-adversarial neural network with a feature extractor, label classifier, domain classifier, and gradient reversal layer. The DANN improved target-domain test accuracy from 57.17% to 62.09%, showing better cross-domain generalization.
