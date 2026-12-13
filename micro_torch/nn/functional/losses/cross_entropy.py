import numpy as np
from micro_torch import Tensor

def manual_cross_entropy(logits,targets,ignore_index):
    *dims, num_classes = logits.shape
    flattened_dim = np.prod(dims)

    logits_data = logits.data.reshape(flattened_dim,num_classes).astype("float32",copy = False)
    targets_data = targets.data.reshape(flattened_dim)

    mask = (targets_data != ignore_index)
    valid_counts = mask.sum()

    logits_max = np.max(logits_data, axis=1,keepdims=True)
    exp_shifted = np.exp(logits_data - logits_max)
    log_sum_exp = np.log(np.sum(exp_shifted, axis = 1, keepdims=True)) + logits_max

    nll = (log_sum_exp.flatten() - logits_data[np.arange(flattened_dim), targets_data] ) * mask
    loss_value = np.sum(nll) / valid_counts

    loss_value = loss_value.astype("float32",copy = False)

    def _cross_entropy_backward(grad_output):
        if logits.requires_grad:
            softmax = exp_shifted / np.sum(exp_shifted, axis = 1 , keepdims=True)

            grad_input = softmax.copy()
            grad_input[np.arange(flattened_dim), targets_data] -= 1
            
            grad_input *= (grad_output/valid_counts)

            grad_input *= mask.reshape(-1,1)

            grad_input = grad_input.reshape(logits.shape).astype(logits.dtype,copy = False)

            if logits.grad is None:
                logits.grad = grad_input
            else:
                logits.grad += grad_input

    requires_grad = logits.requires_grad
    requires_grad = requires_grad and Tensor.build_graph_enabled()
    out = Tensor(
        loss_value,
        requires_grad=requires_grad,
        grad_fn=_cross_entropy_backward if requires_grad else None,
        grad_fn_name="<CrossEntropyBackward>" if requires_grad else None
    )
    
    if requires_grad:
        out._add_parents(logits)

    return out


def cross_entropy(logits, targets, ignore_index = -100):
    return manual_cross_entropy(logits,targets,ignore_index)