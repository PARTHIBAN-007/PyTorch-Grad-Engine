from .ops import sum, cumsum
from .tensor import rand

def multinomial(probs, num_samples=1):
    probs = probs.astype("float32")
    probs = probs / sum(probs, dim=-1, keepdims=True)
    cdf = cumsum(probs, dim=-1)
    assert cdf[..., -1] == 1.0
    
    u = rand(*probs.shape[:-1], num_samples).unsqueeze(-1)
    sampled = sum(u > cdf.unsqueeze(-2), dim=-1)
    return sampled