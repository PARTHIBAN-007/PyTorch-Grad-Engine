from ..base_module import Module
import micro_torch.nn.functional as F

class Softmax(Module):
    def __init__(self,auto = False):
        super().__init__()
        self.auto = auto

    def forward(self,x,dim):
        return F.softmax(x,dim=dim,auto=self.auto)