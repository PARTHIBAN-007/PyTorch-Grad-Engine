import numpy as np
from .tensor import Tensor




def transpose(input,dim1,dim2):
    return input.transpose(dim1,dim2)

def permute(input,*dims):
    return input.permute(dims)

def reshape(input,*shape):
    return input.reshape(shape)

def chunk(input,chunks,dim=0):
    return input.chunk(chunks,dim)


def exp(input):
    return input.exp()

def log(input):
    return input.log()

def pow(input,k):
    return input.pow(k)

def abs(input):
    return input.abs()

def clamp(input,min,max):
    return input.clamp(min,max)

def sqrt(input):
    return input.sqrt()

def sin(input):
    return input.sin()

def cos(input):
    return input.cos()

def tan(input):
    return input.tan()


def sum(input,dim=None,keepdims = False):
    return input.sum(dim,keepdims)

def cumsum(input,dim= None):
    return input.cumsum(dim)

def mean(input,dim = None, keepdims = False):
    return input.mean(dim,keepdims)

def var(input,dim = None, Keepdims = False):
    return input.var(dim,Keepdims)

def max(input,dim = None, keepdims = False):
    return input.max(dim,keepdims)

def argmax(input,dim = None):
    return input.argmax(dim)


def masked_fill(input,mask,value):
    return input.masked_fill(mask,value)

###############################
### MULTI TENSOR OPERATIONS ###
###############################

def concatenate(tensors,dim=0):
    if len(tensors)==0:
        raise ValueError("Concatenate() expects a non-empty list of Tensors")

    tensor_list = [t.data for t in tensors]
    out_data = np.concatenate(tensor_list, axis = dim)

    sizes = [t.shape[dim] for t in tensors]

    def _concat_backward(out_grad):
        offset = 0
        for t,size in zip(tensors,sizes):
            if t.requires_grad:
                grad_idx = [slice(None)] * out_grad.ndim

                grad_idx[dim] = slice(offset,offset + size)
                grad_chunk = out_grad[tuple(grad_idx)]

                if t.grad is None:
                    t.grad = grad_chunk
                else:
                    t.grad += grad_chunk

            offset += size
            
    requires_grad = any(t.requires_grad for t in tensors) and Tensor.build_graph_enabled()

    out = Tensor(
        out_data,
        requires_grad=requires_grad,
        grad_fn= _concat_backward if requires_grad else None,
        grad_fn_name= "<ConcatBackward>" if requires_grad else None
    )
    if requires_grad:
        out._add_parents(*tensors)
    return out

def stack(tensors,dim=0):
    if len(tensors)==0:
        raise ValueError("Stack() expects a non-empty list of tensors")

    data_list = [t.data for t in tensors]
    out_data = np.stack(data_list,axis = dim)

    def _stack_backward(out_grad):
        for i,t in enumerate(tensors):
            if t.requires_grad:
                grad_idx = [slice(None)] * out_grad.ndim
                grad_idx[dim] = i
                grad_chunk = out_grad[tuple(grad_idx)]

                if t.grad is None:
                    t.grad = grad_chunk
                else:
                    t.grad += grad_chunk

    requires_grad = any(t.requires_grad for t in tensors) and Tensor.build_graph_enabled()
    
    out = Tensor(
        out_data,
        requires_grad= requires_grad,
        grad_fn = _stack_backward if requires_grad else None,
        grad_fn_name= "<StackBackward>" if requires_grad else None
    ) 

    if requires_grad:
        out._add_parents(*tensors)

    return out