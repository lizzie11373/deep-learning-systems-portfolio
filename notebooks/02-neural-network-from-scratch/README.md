# Module 2: Neural Network from Scratch

## Overview

This module is part of the larger **Deep Learning Systems Portfolio**. It focuses on ReLU, softmax cross-entropy, forward propagation, backpropagation, parameter updates, MNIST classification.

## Tools

Python, NumPy, MNIST

## Key Implementation

- `relu`
- `relu_der`
- `linear`
- `linear_der`
- `softmax_cross_entropy_loss`
- `softmax_cross_entropy_loss_der`
- `initialize_network`
- `linear_forward`
- `layer_forward`
- `multi_layer_forward`
- `linear_backward`
- `layer_backward`
- `multi_layer_backward`
- `classify`
- `update_parameters`
- `multi_layer_network`


## Result / Evidence

MNIST subset: cost decreased from 2.303 to around 0.158; training accuracy 97.25%; testing accuracy 90.80%.

## What This Demonstrates

- Understanding of the full neural-network training pipeline without relying on high-level frameworks
- Ability to implement forward propagation and backpropagation manually
- Understanding of softmax cross-entropy for multi-class classification
- Ability to connect matrix calculus to model training behavior

## Interview Talking Points

- What does PyTorch autograd automate that this module implements manually?
- Why is the derivative of softmax plus cross-entropy commonly simplified to A - Y?
- How do matrix shapes flow through forward and backward propagation?
- Why do gradients need to be averaged over the batch size?
- How would you debug low training accuracy in a neural network?

## Suggested Interview Summary

> I implemented a neural network from scratch using NumPy, including forward propagation, softmax cross-entropy, backpropagation, and parameter updates. This helped me understand what deep learning frameworks automate under the hood.
