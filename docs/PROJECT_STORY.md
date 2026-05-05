# Project Story

## 30-Second Interview Introduction

This project is a deep learning systems portfolio I built through six hands-on modules. I started with classical machine learning models such as linear regression, ridge regression, and logistic regression. Then I implemented a neural network from scratch using NumPy to understand forward propagation, loss computation, backpropagation, and parameter updates. After that, I improved the training pipeline with dropout, batch normalization, mini-batch training, and Adam-style optimization. I then built PyTorch-based CNN and GAN models for image classification and image generation. The final module focused on domain adaptation, where I implemented a domain-adversarial neural network with a feature extractor, label classifier, domain classifier, and gradient reversal layer to improve target-domain performance.

## 2-Minute Interview Version

The goal of this portfolio was to understand deep learning from both the mathematical and engineering perspectives. In the early modules, I implemented classical models and neural networks from scratch, so I could understand what happens before using high-level frameworks. For example, I implemented softmax cross-entropy and backpropagation manually, which helped me understand how gradients are computed and how parameters are updated.

Then I moved into training optimization. I implemented dropout, batch normalization, mini-batch training, and Adam-style updates. This helped me understand common techniques used to improve generalization and stabilize training.

After that, I used PyTorch to build more applied models. The CNN module focused on image classification and achieved about 91% test accuracy. The GAN module focused on adversarial image generation, where I implemented both the generator and discriminator and trained them using adversarial losses.

The final and strongest module was domain-adversarial learning. I trained a source-only classifier and observed that it performed well on the source test set but generalized poorly to the target domain. Then I implemented a DANN architecture with a gradient reversal layer to learn domain-invariant features. The model improved target-domain test accuracy from 57.17% to 62.09%, showing better generalization across domain shift.

## Why This Matters for Applied AI Engineer Roles

This project demonstrates that I can do more than call pre-built APIs. I understand how models are trained, optimized, evaluated, and debugged. It also shows my ability to work across different AI paradigms: supervised learning, deep neural networks, computer vision, generative modeling, and domain adaptation.
