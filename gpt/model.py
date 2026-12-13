import micro_torch.nn.functional as F
import micro_torch
from micro_torch.tensor import Tensor
import micro_torch.nn as nn
from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 65
    max_seq_len: int = 256
    embed_dim: int = 384
    mlp_ratio: int = 4
    num_blocks: int = 6
    num_heads: int = 6
    mlp_dropout_p: float = 0.0
    attn_dropout_p: float = 0.0
    auto_grad: bool = False

class Embeddings(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.config = config
        self.char_embeddings = nn.Embedding(config.vocab_size, config.embed_dim)
        self.positional_embeddings = nn.Embedding(config.max_seq_len, config.embed_dim)

    def forward(self, input_ids):
        batch_size, seq_length = input_ids.shape

        x = self.char_embeddings(input_ids)
        pos_ids = micro_torch.arange(0,seq_length)
        pos_embed = self.positional_embeddings(pos_ids).reshape(1,seq_length,self.config.embed_dim)
        x = x + pos_embed

        return x

class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads

        self.qkv_proj = nn.Linear(self.embed_dim, 3*self.embed_dim,auto = config.auto_grad)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim,auto = config.auto_grad)
        
        self.attn_drop = nn.Dropout(dropout_p=config.attn_dropout_p)
        self.proj_drop = nn.Dropout(dropout_p=config.attn_dropout_p)

        causal_positions = (micro_torch.tril(micro_torch.ones((1,1,config.max_seq_len, config.max_seq_len))) == 0 )
        causal_mask = micro_torch.masked_fill(micro_torch.zeros((1,1,config.max_seq_len, config.max_seq_len)), causal_positions,value = float('-inf'))
        self.register_buffer("causal_mask",causal_mask,persistent=False)

    def forward(self,x):
        batch_size, seq_len, embed_dim = x.shape
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, self.num_heads, 3 * self.head_dim)

        qkv = qkv.transpose(1,2)

        q,k,v = micro_torch.chunk(qkv,3,dim=-1)

        attn_scores = (q @ k.transpose(-2,-1)) / (self.head_dim ** 0.5)

        attn_scores = attn_scores + self.causal_mask[:,:,:seq_len,:seq_len].astype(attn_scores.data.dtype)

        attn_weights = F.softmax(attn_scores,dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        context = attn_weights @ v

        context = context.transpose(1,2).reshape(batch_size, seq_len,embed_dim)
        output = self.out_proj(context)
        output = self.proj_drop(output)            

        return output

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_size = config.embed_dim * config.mlp_ratio
        self.intermediate_dense = nn.Linear(config.embed_dim, hidden_size, auto = config.auto_grad)
        self.activation = nn.ReLU()
        self.intermediate_dropout = nn.Dropout(config.mlp_dropout_p)
        self.out_proj = nn.Linear(hidden_size, config.embed_dim, auto=config.auto_grad)
        self.out_drop = nn.Dropout(config.mlp_dropout_p)

    def forward(self, x):
        x = self.intermediate_dense(x)
        x = self.activation(x)
        x = self.intermediate_dropout(x)
        x = self.out_proj(x)
        x = self.out_drop(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.embed_dim
        self.attn = Attention(config)
        self.layernorm1 = nn.LayerNorm(config.embed_dim, auto = config.auto_grad)
        self.ffnn = FeedForward(config)
        self.layernorm2 = nn.LayerNorm(config.embed_dim, auto = config.auto_grad)

    def forward(self,x):
        x = x + self.attn(self.layernorm1(x))
        x = x + self.ffnn(self.layernorm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = Embeddings(config)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(config) for _ in range(config.num_blocks)
            ]
        )

        self.final_lm = nn.LayerNorm(config.embed_dim,auto=config.auto_grad)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, auto = config.auto_grad)

        self.apply(_init_weights)

    def forward(self, x):
        x = self.embeddings(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_lm(x)
        x = self.lm_head(x)

        return x


def _init_weights(module):
    if isinstance(module, nn.Linear):
        micro_torch.nn.init.normal_(module.weight, mean=0, std=0.02)
        if module.bias is not None:
            micro_torch.nn.init.zeros_(module.bias)

    elif isinstance(module, nn.Embedding):
        micro_torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    elif isinstance(module, nn.LayerNorm):
        if module.weight is not None:
            micro_torch.nn.init.ones_(module.weight)
        if module.bias is not None:
            micro_torch.nn.init.zeros_(module.bias)

