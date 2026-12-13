from micro_torch import Tensor
import numpy as np

def auto_dropout(input,dropout_p, training = True):
    if not training or dropout_p==0.0:
        return input

    mask = (np.random.random_sample(input.data.shape) >= dropout_p).astype(input.dtype, copy = False)
    ratio = 1/(1-dropout_p)
    mask *= ratio

    return input * ratio

def manual_dropout(input,dropout_p, training = True):
    if not training or dropout_p==0.0:
        return input

    mask = (np.random.random_sample(input.data.shape) >= dropout_p).astype(input.dtype, copy = False)
    ratio = 1/(1-dropout_p)
    mask *= ratio

    out_data = input * ratio

    def _dropdown_backward(input_grad):
        if input.requires_grad:
            self_grad = input_grad * mask
            if input.grad is None:
                input.grad = self_grad
            else:
                input.grad += self_grad
            self_grad = None

    requires_grad = input.requires_grad and Tensor.build_graph_enabled()
    out = Tensor(
        out_data,
        requires_grad= requires_grad,
        grad_fn= _dropdown_backward if requires_grad else None,
        grad_fn_name= "<DropoutBackward" if requires_grad else None
    )

    if requires_grad:
        out._add_parents(input)

    return out

def dropout(input, dropout_p, training=True, auto=False):
    if auto:
        return auto_dropout(input, dropout_p, training)
    else:
        return manual_dropout(input, dropout_p, training)


    