import numpy as np
from micro_torch import Tensor

def auto_softmax(x,dim=-1):
    max_x = x.max(dim=dim, keepdims = True)
    x_shifted = x - max_x
    exp_x = x_shifted.exp()
    sum_exp = exp_x.sum(dim=dim, keepdims=True)
    return exp_x / sum_exp

def manual_softmax(x, dim=-1):
    x_arr = x.data
    max_val = np.max(x_arr, axis = dim, keepdims= True)
    shifted = x_arr - max_val
    exp_x = np.exp(shifted)
    sum_exp = np.sum(exp_x, axis = dim, keepdims= True)
    out_data = exp_x / sum_exp

    def _softmax_backward(grad_output):
        if x.requires_grad:
            sum_grad_s = np.sum(grad_output * out_data, axis = dim, keepdims= True)
            grad_input = out_data * (grad_output - sum_grad_s)

            if x.grad is None:
                x.grad = grad_input
            else:
                x.grad += grad_input

    requires_grad = x.requires_grad and Tensor.build_graph_enabled()
    out = Tensor(
        out_data,
        requires_grad= requires_grad,
        grad_fn= _softmax_backward if requires_grad else None,
        grad_fn_name= "<SoftmaxBackward>" if requires_grad else None
    )

    if requires_grad:
        out._add_parents(x)

    return out

def softmax(x,dim=-1, auto = False):
    if auto:
        return auto_softmax(x,dim=dim)
    else:
        return manual_softmax(x,dim)
    