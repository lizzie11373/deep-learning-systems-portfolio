# Interview Guide

## Core Project Questions

### Q: How would you describe this project?

A: This is a structured deep learning systems portfolio covering classical ML, neural networks from scratch, optimization techniques, CNN image classification, GAN image generation, and domain-adversarial learning. It demonstrates my ability to implement, train, evaluate, and analyze different types of ML/DL models.

### Q: What was the strongest part of the project?

A: The domain-adversarial neural network module. I implemented a feature extractor, label classifier, domain classifier, and gradient reversal layer to improve target-domain performance. The source-only model achieved 57.17% target test accuracy, while the DANN model improved it to 62.09%.

### Q: What did you learn from implementing neural networks from scratch?

A: I learned what frameworks like PyTorch automate under the hood: forward propagation, loss computation, backpropagation, gradient calculation, and parameter updates. This helped me debug training issues more effectively later when using PyTorch.

## Module 1: Classical ML Foundations

### Q: Why use polynomial features with linear regression?

A: Polynomial features allow a linear model to fit nonlinear patterns while keeping the model linear with respect to its parameters.

### Q: What does ridge regression do?

A: Ridge regression adds an L2 penalty on model weights, discouraging large coefficients and reducing overfitting.

### Q: Why use cross-validation?

A: Cross-validation estimates generalization performance and helps choose hyperparameters such as regularization strength without relying only on training error.

## Module 2: Neural Network from Scratch

### Q: Why use softmax for multi-class classification?

A: Softmax converts raw logits into a probability distribution over classes, where all class probabilities sum to one.

### Q: Why does softmax cross-entropy often simplify to A - Y in backpropagation?

A: When combining softmax with cross-entropy, the derivative of the loss with respect to the logits simplifies to predicted probabilities minus one-hot labels, which makes gradient computation efficient and numerically convenient.

## Module 3: Optimization Techniques

### Q: What is dropout?

A: Dropout randomly disables a subset of neurons during training to reduce co-adaptation and improve generalization. During inference, all neurons are used.

### Q: What is batch normalization?

A: Batch normalization normalizes activations within a mini-batch and learns scale and shift parameters. It helps stabilize training and can allow faster convergence.

### Q: Why use Adam or momentum?

A: Momentum smooths gradient updates by accumulating velocity, while Adam adapts learning rates using estimates of first and second moments of gradients.

## Module 4: CNN Image Classification

### Q: Why are CNNs useful for images?

A: CNNs exploit spatial structure through local receptive fields and weight sharing, making them more parameter-efficient and better suited for image patterns than fully connected networks.

### Q: What does pooling do?

A: Pooling reduces spatial resolution, lowers computation, and adds some translation robustness.

## Module 5: GAN Image Generation

### Q: How does a GAN work?

A: A GAN trains two networks adversarially. The generator learns to produce fake samples, while the discriminator learns to distinguish real from fake samples. The generator improves by trying to fool the discriminator.

### Q: Why is GAN training unstable?

A: The generator and discriminator are optimizing against each other, so training dynamics can oscillate. Problems such as mode collapse can occur when the generator learns only a limited subset of the data distribution.

## Module 6: Domain-Adversarial Learning

### Q: What problem does domain adaptation solve?

A: Domain adaptation addresses the case where the training data and deployment data come from different distributions. The goal is to learn features that generalize better from source to target domain.

### Q: How does gradient reversal work?

A: During the forward pass, the gradient reversal layer acts like an identity function. During backpropagation, it multiplies the gradient by a negative value, causing the feature extractor to learn representations that confuse the domain classifier.

### Q: Why did source accuracy decrease while target accuracy increased?

A: The model traded some source-specific performance for more domain-invariant features. This can reduce source accuracy but improve target-domain generalization, which is the main goal of domain adaptation.

## Strong Closing Answer

The main value of this project is that it shows I understand AI models at multiple levels: mathematical foundations, from-scratch implementation, PyTorch engineering, model optimization, generative learning, and transfer across domain shift. For Applied AI Engineer roles, it gives me a strong ML/DL foundation that I can combine with LLM/RAG product projects.
