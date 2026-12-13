# PyTorch Grad Engine

A NumPy-based educational deep learning library that progressively implements PyTorch-inspired tensor operations, automatic differentiation, neural-network layers, and a GPT-style decoder model.

This repository is built to make the internals of tensors and autograd visible: computations are represented by `Tensor` objects, and gradients are propagated through backward functions stored in a dynamic computation graph.


## Features

### Tensor Engine

The core `Tensor` implementation in `micro_torch/tensor.py` provides:

- NumPy-backed tensor storage
- Elementwise binary operations
- Matrix multiplication
- Unary operations
- Comparisons
- Broadcasting-aware operations
- Dimension operations such as reshape, transpose, squeeze, and unsqueeze
- Reduction operations
- Gradient storage and graph traversal
- `.backward()` with topological gradient propagation
- `no_grad` context/decorator support
- Tensor factory functions

### Automatic and Manual Gradients

Operations can build an autograd graph or use manually implemented NumPy kernels. The `auto_grad` configuration is passed through the GPT model so supported linear and softmax paths can use either mode.

### Neural Network API

The `micro_torch.nn` package includes PyTorch-style modules and functional functions:

- `Module`, `Sequential`, and `ModuleList`
- `Linear`
- `Embedding`
- `Dropout`
- `LayerNorm`
- `ReLU`
- `Softmax`
- `CrossEntropyLoss`
- Parameter iteration and module application
- Weight and bias initialization helpers
- Buffer registration

### Optimizer

`micro_torch.optim.AdamW` implements parameter groups, first/second moment estimates, bias correction, weight decay, gradient reset, and optimizer state serialization/loading.

### GPT Model

`gpt/model.py` implements a character-level GPT-style decoder with:

- Token embeddings
- Positional embeddings
- Multi-head self-attention
- Causal attention masking
- Attention and projection dropout
- Pre-layer normalization
- MLP blocks with ReLU activation
- Residual connections
- Final layer normalization
- Vocabulary projection


## References:
- [ExploratoryDataAdventures - Autogradless Transformer](https://youtu.be/1ceCvJvyjzM?si=DmsQBTsYlpuhG69r)
- [ExploratoryDataAdventures - MyTorch](https://youtube.com/playlist?list=PL16vydMdqFg9D8lvwQILT7hY6ErE8hVHQ&si=CKA4prZoBByJeH4f)
- [Github](https://github.com/priyammaz/MyTorch)