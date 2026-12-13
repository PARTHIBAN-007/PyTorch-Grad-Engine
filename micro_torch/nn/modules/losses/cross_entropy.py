from ..base_module import Module
import micro_torch.nn.functional as F

class CrossEntropyLoss(Module):
    def __init__(self):
        super().__init__()

    def forward(self,logits,targets):
        return F.cross_entropy(logits, targets)