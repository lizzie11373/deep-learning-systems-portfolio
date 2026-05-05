# Module 5: GAN Image Generation

## Overview

This module is part of the larger **Deep Learning Systems Portfolio**. It focuses on Generator, discriminator, binary cross-entropy loss, adversarial training, qualitative image generation.

## Tools

Python, PyTorch, GANs

## Key Implementation

- `noise`
- `Generator`
- `Discriminator`
- `DLoss`
- `GLoss`


## Result / Evidence

Trained a GAN with adversarial generator/discriminator losses; generated samples were tracked qualitatively across epochs.

## What This Demonstrates

- Understanding of adversarial learning and generative modeling
- Ability to define generator and discriminator architectures
- Ability to implement discriminator and generator loss functions
- Ability to reason about qualitative model outputs and GAN instability

## Interview Talking Points

- What is the objective of the generator?
- What is the objective of the discriminator?
- Why can GAN training be unstable?
- What is mode collapse?
- Why do we detach fake samples when training the discriminator?

## Suggested Interview Summary

> I implemented a GAN with generator and discriminator networks trained adversarially. This module helped me understand generative modeling, adversarial objectives, and why GAN training can be unstable.
