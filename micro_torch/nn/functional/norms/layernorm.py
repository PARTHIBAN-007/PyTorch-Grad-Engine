import numpy as np
from micro_torch import Tensor


def reshape_for_layernorm(x):
    reshaped = False
    *dims, embed_dim = x.shape

    if len(dims)>1:
        reshaped = True

    x = x.reshape(-1,embed_dim)
    return x, dims, reshaped

def auto_layernorm(input, weight, bias, eps = 1e-5):
    input, dims, reshaped_flag = reshape_for_layernorm(input)
    embed_dim = input.shape[-1]

    var_x = (input.var(dim=-1,keepdims = True) + eps)
    norm_x = (input - input.mean(dim=-1, keepdims = True)) / var_x ** 0.5

    if weight:
        scale_shifted_x = norm_x * weight.reshape(1,-1)
    else:
        scale_shifted_x = norm_x

    if bias:
        scale_shifted_x = scale_shifted_x + bias.reshape(1,-1)

    if reshaped_flag:
        scale_shifted_x = scale_shifted_x.reshape(*dims,embed_dim)

    return scale_shifted_x

def manual_layernorm(input, weight, bias, eps = 1e-5, *args):

    input, dims, reshaped_flag = reshape_for_layernorm(input)
    embed_dim = input.shape[-1]

    input_arr = input.data
    weight_arr = weight.data if weight is not None else None
    beta_arr = bias.data if bias is not None else None

    mean = np.mean(input_arr, axis=-1, keepdims=True)
    var = np.var(input_arr, axis=-1, keepdims=True)
    inv_std = np.reciprocal(np.sqrt(var + eps))

    x_hat = (input_arr - mean) * inv_std

    if weight_arr is not None:
        output = np.multiply(x_hat, weight_arr.reshape(1,-1))
    else:
        output = x_hat

    if beta_arr is not None:
        output += beta_arr.reshape(1,-1)

    if reshaped_flag:
        output = output.reshape(*dims, embed_dim)

    def _layernorm_backward(grad_output):
        if reshaped_flag:
            grad_output = grad_output.reshape(-1, embed_dim)

        if weight is not None:
            if weight.requires_grad:
                grad_gamma = np.sum(grad_output * x_hat , axis=0)
                if weight.grad is None:
                    weight.grad = grad_gamma
                else:
                    weight.grad += grad_gamma

        if bias is not None:
            if bias.requires_grad:
                grad_beta = np.sum(grad_output, axis=0)
                if bias.grad is None:
                    bias.grad = grad_beta
                else:
                    bias.grad += grad_beta

        if input.requires_grad:
            dx_hat = grad_output * weight_arr if weight_arr is not None else grad_output
            mean_dx_hat = np.mean(dx_hat,axis=-1,keepdims=True)
            mean_mean_dx_hat = np.mean(dx_hat * x_hat ,axis=-1, keepdims=True)
            grad_input = inv_std * (dx_hat - mean_dx_hat - x_hat * mean_mean_dx_hat)

            if reshaped_flag:
                grad_input = grad_input.reshape(*dims, embed_dim)
            if input.grad is None:
                input.grad = grad_input
            else:
                input.grad += grad_input
                
    requires_grad = input.requires_grad or \
                        (weight is not None and weight.requires_grad) or \
                        (bias is not None and bias.requires_grad)
    requires_grad = requires_grad and Tensor.build_graph_enabled()
    output = Tensor(
        output, 
        requires_grad=requires_grad,
        grad_fn=_layernorm_backward if requires_grad else None, 
        grad_fn_name="<LayerNormBackward>" if requires_grad else None
    )

    if requires_grad:
        output._add_parents(input, weight, bias)

    return output

def layernorm(input, weight, bias, eps = 1e-5, auto = False):
    if auto:
        return auto_layernorm(input,weight,bias,eps)
    else:
        return manual_layernorm(input,weight,bias,eps)