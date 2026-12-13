from ..base_module import Module
import micro_torch.nn.functional as F
import numpy as np
import micro_torch

class LayerNorm(Module):
    def __init__(self, normalized_shape, weight = True, bias = True, eps = 1e-5,auto = False):
        super().__init__()
        if isinstance(normalized_shape,int):
            normalized_shape = (normalized_shape,)

        self.normalized_shape = tuple(normalized_shape)
        self.embed_dim = int(np.prod(normalized_shape))
        self.auto = auto
        self.eps = eps

        self.weight = micro_torch.ones((self.embed_dim,) , requires_grad= True) if weight else None
        self.bias = micro_torch.zeros((self.embed_dim,), requires_grad=True) if bias else None

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):

        original_shape = x.shape
        norm_ndim = len(self.normalized_shape)

        if norm_ndim > 1:
            new_shape = (*original_shape[:-norm_ndim], self.embed_dim)
            x_reshaped = x.reshape(*new_shape)
        else:
            x_reshaped = x

        out = F.layernorm(
            x_reshaped,
            self.weight,
            self.bias,
            eps = self.eps,
            auto = self.auto,
        )

        if norm_ndim>1:
            out = out.reshape(original_shape)

        return out

    def __repr__(self):
        return f"LayerNorm({self.normalized_shape}, bias={self.bias is not None})"

