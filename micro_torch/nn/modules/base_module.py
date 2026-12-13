import numpy as np
from micro_torch import Tensor

class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}
        self._buffers = {}
        self._non_persistent_buffers = set()
        self.training = True

    def __setattr__(self, name, value):
        if "_modules" not in self.__dict__:
            if isinstance(value,(Module,Tensor)):
                raise RuntimeError(
                    F"Cannot assign {type(value).__name__} to {name} before calling super().__init__ in your module subclass"
                )
                pass
            return object.__setattr__(self,name,value)

        if isinstance(value,Tensor):
            self._parameters[name] = value
        elif isinstance(value,Module):
            self._modules[name] = value

        return object.__setattr__(self, name, value)

    def parameters(self, memo = None):
        if memo is None:
            memo = set()

        for param in self._parameters.values():
            ptr = id(param.data)

            if param is not None and ptr not in memo:
                memo.add(ptr)
                yield param

        for module in self._modules.values():
            yield from module.parameters(memo)

    
    def register_buffer(self,name,tensor,persistent = True):
        if not isinstance(tensor,Tensor):
            raise TypeError("Buffers must be Tensors")
        self._buffers[name] = tensor

        if not persistent:
            self._non_persistent_buffers.add(name)

        object.__setattr__(self,name, tensor)

    def apply(self,fn):
        fn(self)
        for m in self._modules.values():
            m.apply(fn)
        return self

    def _extra_repr(self):
        return ""

    def _repr(self, indent=0):
        model_name = self.__class__.__name__
        ind = "   " * indent
        extra = self._extra_repr()
        if not self._modules:  # leaf
            return f"{ind}{model_name}({extra})\n"
        s = f"{ind}{model_name}(\n"
        for key, val in self._modules.items():
            s += f"{ind}  ({key}): {val._repr(indent + 1).lstrip()}"
        s += f"{ind})\n"
        return s

    def __repr__(self):
        return self._repr(indent=0).rstrip()

    def __call__(self,*args,**kwargs):
        return self.forward(*args,**kwargs)
    
        
    def train(self):
        self.training = True
        for m in self._modules.values():
            m.train()

    def eval(self):
        self.training = False
        for m in self._modules.values():
            m.eval()        

        