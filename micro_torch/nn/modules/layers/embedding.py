import math
import micro_torch.nn.functional as F
from ..base_module import Module
from ... import initializations as init
import micro_torch

class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        limit = 1.0 / math.sqrt(embedding_dim)
        self.weight = micro_torch.zeros((num_embeddings,embedding_dim),requires_grad=True)
        init.uniform_(self.weight,-limit,limit)

    def __call__(self, indices):
        return self.forward(indices)

    def __repr__(self):
        return f"Embedding(num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim})"

    def forward(self,indices):
        return F.embedding(indices=indices,weight = self.weight)