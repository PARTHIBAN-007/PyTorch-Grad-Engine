from ..base_module import Module
import micro_torch.nn.functional as F

class ReLU(Module):
    def __init__(self, auto=False):
        super().__init__()
        self.auto = auto
    
    def forward(self, x):
        return F.relu(x, auto=self.auto)
    

