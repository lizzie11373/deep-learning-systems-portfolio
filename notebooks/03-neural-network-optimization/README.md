# Module 3: Neural Network Optimization Techniques

## Overview

This module is part of the larger **Deep Learning Systems Portfolio**. It focuses on Dropout, batch normalization, mini-batch training, momentum/Adam-style optimization, learning-rate decay.

## Tools

Python, NumPy, MNIST

## Key Implementation

- `dropout`
- `dropout_der`
- `batchnorm`
- `batchnorm_der`
- `initialize_velocity`
- `initialize_bnorm_params`
- `update_parameters_with_momentum_Adam`
- `multi_layer_network`
- `classify`


## Result / Evidence

MNIST full dataset: network reached 96.748% training accuracy and 96.170% testing accuracy.

## What This Demonstrates

- Understanding of model regularization and training stabilization techniques
- Ability to implement dropout and batch normalization forward/backward passes
- Ability to use mini-batch training, learning-rate decay, and Adam-style optimization
- Ability to analyze training and testing accuracy improvements

## Interview Talking Points

- How does inverted dropout behave differently during training and inference?
- What does batch normalization normalize, and why can it stabilize training?
- How does momentum/Adam improve basic gradient descent?
- What is the trade-off between batch size, convergence stability, and compute cost?
- Why can regularization improve test accuracy even if it hurts training accuracy?

## Suggested Interview Summary

> I extended the neural network training pipeline with dropout, batch normalization, mini-batch training, and Adam-style optimization to improve generalization and training stability.
