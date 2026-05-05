# 中文学习指南：如何真正理解这个项目并用于面试

## 项目总定位

这个项目不要讲成“我完成了 6 个作业”。你要讲成：

> 我整理并实现了一个 Deep Learning Systems Portfolio，从传统机器学习开始，逐步过渡到手写神经网络、训练优化、CNN 图像分类、GAN 图像生成，最后实现 Domain-Adversarial Neural Network 来处理 domain shift。

它证明的是：你不仅会调用 PyTorch，也理解模型训练的底层逻辑。

## 总主线

```text
传统机器学习 → 手写神经网络 → 优化技巧 → CNN → GAN → Domain Adaptation
```

这条线要牢记。面试时，项目故事要围绕这条线展开。

## Module 1：Classical ML Foundations

你需要理解：

- Linear regression 预测连续值。
- Polynomial feature transformation 让线性模型可以拟合非线性关系。
- Ridge regression 加 L2 regularization，防止参数过大和 overfitting。
- K-fold cross-validation 用来选择 lambda。
- Logistic regression 用 sigmoid 输出二分类概率。
- Binary cross-entropy 用来惩罚错误的概率预测。

面试一句话：

> I implemented polynomial linear regression, ridge regression, and logistic regression from scratch, which gave me a foundation in loss functions, regularization, cross-validation, and gradient-based optimization.

## Module 2：Neural Network from Scratch

你需要理解：

- Forward propagation：从输入算到输出。
- Softmax：把 logits 转成多分类概率。
- Cross-entropy：衡量预测概率和真实标签之间的差距。
- Backpropagation：从 loss 反向计算每个参数的梯度。
- Parameter update：用梯度下降更新 W 和 b。

最重要的面试点：

> Implementing neural networks from scratch helped me understand what PyTorch autograd does under the hood.

## Module 3：Optimization Techniques

你需要理解：

- Dropout：训练时随机关掉部分神经元，减少 overfitting。
- Batch normalization：让每层输入分布更稳定，使训练更稳定。
- Mini-batch training：比 full batch 更高效，比 single sample 更稳定。
- Momentum / Adam：让优化更稳定、更快。

面试一句话：

> I improved the neural-network training pipeline with dropout, batch normalization, mini-batch training, and Adam-style optimization.

## Module 4：CNN Image Classification

你需要理解：

- CNN 适合图像，因为它能利用局部空间结构。
- Convolution filters 学习局部 pattern，例如边缘、纹理、形状。
- Pooling 降低尺寸和计算量。
- PyTorch training loop 通常包括 forward、loss、backward、optimizer.step。

结果：

- Train accuracy: 94.506%
- Test accuracy: 91.000%

面试一句话：

> I built and trained a CNN classifier in PyTorch and evaluated model generalization using train and test accuracy.

## Module 5：GAN Image Generation

你需要理解：

- Generator 从随机噪声生成 fake image。
- Discriminator 判断图片是真实还是生成。
- 两者对抗训练。
- GAN 的难点是训练不稳定，可能出现 mode collapse。

面试一句话：

> I implemented a GAN with custom generator and discriminator networks and trained them adversarially using binary cross-entropy losses.

## Module 6：Domain-Adversarial Neural Network

这是整个项目最强的部分。

你需要理解：

- Source domain：训练数据来源。
- Target domain：希望泛化到的新数据分布。
- Domain shift：source 和 target 分布不一致，导致模型泛化差。
- Feature extractor：提取特征。
- Label classifier：预测类别。
- Domain classifier：判断样本来自 source 还是 target。
- Gradient reversal layer：正向传播时不改变特征，反向传播时反转梯度，让 feature extractor 学到让 domain classifier 难以区分的特征。

结果：

- Source-only target test accuracy: 57.17%
- DANN target test accuracy: 62.09%

面试解释：

> The source-only model performed well on the source domain but poorly on the target domain. After applying domain-adversarial training, the model learned more domain-invariant features. Source accuracy dropped, but target accuracy improved, which is the goal of domain adaptation.

## 最终面试项目介绍

你可以背这个版本：

> This project is a structured deep learning systems portfolio. I started with classical ML models such as linear regression, ridge regression, and logistic regression. Then I implemented a neural network from scratch using NumPy to understand forward propagation, softmax cross-entropy, backpropagation, and parameter updates. I then improved the training pipeline with dropout, batch normalization, mini-batch training, and Adam-style optimization. After that, I built PyTorch-based CNN and GAN models for image classification and image generation. The final module focused on domain adaptation, where I implemented a DANN architecture with a feature extractor, label classifier, domain classifier, and gradient reversal layer. This improved target-domain test accuracy from 57.17% to 62.09%.

## 你还需要补强什么

这个项目非常适合作为 ML/DL foundation project。申请 Applied AI Engineer 时，建议再补一个 LLM/RAG 项目，因为很多岗位现在更重视 LLM application、RAG、agent、tool calling、evaluation 和 deployment。
