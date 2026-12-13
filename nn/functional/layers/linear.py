import numpy as np
from tensor import Tensor


def reshape_for_linear(x):
    reshaped = False
    *dims , in_features = x.shape

    if len(dims)>1:
        reshaped = True

    if reshaped:
        x = x.reshape(np.prod(dims),in_features)
    return x,dims, reshaped

def auto_linear(input, weight, bias = None, *args):
    input, dims, reshpaed_flag = reshape_for_linear(input)
    out_features = weight.shape[0]

    output = input @ weight.transpose(-1,-2)
    if bias is not None:
        output = output + bias.reshape(1,-1)

    if reshpaed_flag:
        output = output.reshape(*dims,out_features)
    return output

def manual_linear(input,weight,bias=None, *args):
    input, dims , reshaped_flag = reshape_for_linear(input)
    out_features, in_features = weight.shape

    input_arr = input.data
    weight_arr = weight.data.T

    if bias is not None:
        bias_arr = bias.data

    output = np.matmul(input_arr,weight_arr)
    if bias is not None:
        output = output + bias_arr.reshape(1,-1)
    if reshaped_flag:
        output = output.reshape(*dims,out_features)

    def _linear_backward(grad_output):
        print(type(grad_output))
        if reshaped_flag:
            grad_output = grad_output.reshape(-1,out_features)

        if weight.requires_grad:
            grad_w = np.matmul(grad_output.T, input_arr)
            if weight.grad is None:
                weight.grad = grad_w
            else:
                weight.grad += grad_w
            grad_w = None

        if bias is not None and bias.requires_grad:
            grad_b = grad_output.sum(axis=0)
            if bias.grad is None:
                bias.grad = grad_b
            else:
                bias.grad += grad_b
            grad_b = None

        if input.requires_grad:
            grad_input = np.matmul(grad_output, weight_arr.T)
            grad_input = grad_input.reshape(*dims,in_features)

            if input.grad is None:
                input.grad = grad_input
            else:
                input.grad += grad_input
            grad_input = None

    requires_grad = input.requires_grad or weight.requires_grad or \
                                (bias is not None and bias.requires_grad)
    requires_grad = requires_grad and Tensor.build_graph_enabled()
    output = Tensor(
        output, 
        requires_grad=requires_grad,
        grad_fn=_linear_backward if requires_grad else None,
        grad_fn_name="<LinearBackward>" if requires_grad else None
    )

    if requires_grad:
        output._add_parents(input, weight, bias)
        
    return output

def linear(input,weight,bias = None, auto = False):
    if auto:
        return auto_linear(input,weight,bias)
    else:
        return manual_linear(input,weight,bias)