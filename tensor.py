import numpy as np
import weakref

class Tensor:
    _build_graph = True

    def __init__(self,
                 data,
                 requires_grad = False,
                 grad_fn = None,
                 grad_fn_name = None,
                 dtype = None):
        self._data = np.array(data,dtype=dtype)

        self.requires_grad = requires_grad
        self.grad_fn = grad_fn
        self.grad_fn_name = grad_fn_name
        self.grad = None
        self._is_leaf = self.requires_grad and self.grad_fn is None
        self._parents = ()
    
    @property
    def data(self):
        return self._data

    @data.setter
    def data(self,value):
        self._data = np.array(value)
        return self

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def shape(self):
        return self._data.shape

    @property
    def ndim(self):
        return len(self._data.shape)

    def __repr__(self):
        data = self._data
        data_str = np.array2string(
            data,
            separator = " ",
            precision = 5,
            floatmode = "fixed",
            max_line_width = 80
        )

        lines = data_str.split("\n")
        if len(lines) > 1:
            indent = " " * len("tensor(")
            data_str = lines[0] + "\n" + "\n".join(indent + line for line in lines[1:])

        grad_info = ""
        if getattr(self,"requires_grad", False):
            if getattr(self,"grad_fn", None) is not None:
                grad_info = f", grad_fn={self.grad_fn_name}"
            else:
                grad_info = ", requires_grad=True"


        return f"tensor({data_str}{grad_info})"

    @classmethod
    def build_graph_enabled(cls):
        return cls._build_graph

    @staticmethod
    def _check_broadcast(a,b):
        if (len(a.shape)!=len(b.shape)) and (a.requires_grad and b.requires_grad):
            raise ValueError(f"Incompatible Operation between {a.shape} and {b.shape}")
        

    def _broadcast_grad_accumulate(self,x_shape,x_grad):
        grad_shape = x_grad.shape
        assert len(x_shape) == len(grad_shape) , "Gradient and tensor must be the same length! only different by broadcasting"

        sum_axes = [idx for idx,(x_dim,grad_dim) in enumerate(zip(x_shape,grad_shape)) if x_dim==1 and grad_dim!=1]

        if sum_axes:
            x_grad = np.sum(x_grad,axis = tuple(sum_axes),keepdims= True)

        return x_grad

    def _add_parents(self,*parents):
        if not isinstance(parents,(list,tuple)):
            parents = (parents)
        self._parents = self._parents + tuple(weakref.ref(p) for p in parents if p is not None)
    

    def __add__(self,val):
        if isinstance(val,Tensor):
            self._check_broadcast(self,val)

            val_data = val.data
            val_requires_grad = val.requires_grad
            val_shape = val.shape

        else:
            val_data = np.array(val,dtype = self.dtype)
            val_requires_grad = False
            val_shape = None

        output = np.add(self.data,val_data)

        def _add_backward(input_grad):
            if self.requires_grad:
                self_grad = self._broadcast_grad_accumulate(self.shape,input_grad)
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad

                self_grad = None

            if val_requires_grad:
                val_grad = self._broadcast_grad_accumulate(val_shape,input_grad)
                if val.grad is None:
                    val.grad = val_grad
                else:
                    val.grad += val_grad

                val_grad = None

        requires_grad = self.requires_grad or val_requires_grad
        output = Tensor(output,
                        requires_grad = requires_grad,
                        grad_fn = _add_backward if requires_grad else None,
                        grad_fn_name = "<AddBackward>" if requires_grad else None,)

        if requires_grad:
            output._add_parents(self,val if isinstance(val,Tensor) else None)

        return output

    def __radd__(self,val):
        return self + val

    def __sub__(self,val):
        if isinstance(val,Tensor):
            self._check_broadcast(self,val)
            val_data = val.data
            val_requires_grad = val.requires_grad
            val_shape = val.shape
        else:
            val_data = np.array(val,dtype = self.dtype)
            val_requires_grad = False
            val_shape = None

        out = np.subtract(self.data,val_data)

        def _sub_backward(input_grad):
            if self.requires_grad:
                self_grad = self._broadcast_grad_accumulate(self.shape,input_grad)

                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad

                self_grad = None

            if val_requires_grad:
                val_grad = self._broadcast_grad_accumulate(val_shape,-input_grad)

                if val.grad is None:
                    val.grad = val_grad
                else:
                    val.grad += val_grad

                val_grad = None

        requires_grad = (self.requires_grad or val_requires_grad)

        out = Tensor(out,
                        requires_grad= requires_grad,
                        grad_fn = _sub_backward if requires_grad else None,
                        grad_fn_name = "<SubBackward>" if requires_grad else None)

        if requires_grad:
            out._add_parents(self,val if isinstance(val,Tensor) else None)

        return out    

    def __rsub__(self,val):
        return -1 * self + val   

    def __mul__(self,val):
        if isinstance(val,Tensor):
            self._check_broadcast(self,val)
            val_data = val.data
            val_requires_grad = val.requires_grad
            val_shape = val.shape
        else:
            val_data = np.array(val,dtype = self.dtype)
            val_requires_grad = False
            val_shape = None

        out = np.multiply(self.data , val_data)

        def _mul_backward(input_grad):
            if self.requires_grad:
                self_grad = self._broadcast_grad_accumulate(self.shape,input_grad * val_data)

                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad

                self_grad = None

            if val_requires_grad:
                val_grad = self._broadcast_grad_accumulate(val_shape,input_grad * self.data)

                if val.grad is None:
                    val.grad = val_grad
                else:
                    val.grad += val_grad

                val_grad = None

        requires_grad = self.requires_grad or val.requires_grad

        out = Tensor(out,
                     requires_grad = requires_grad,
                     grad_fn = _mul_backward if requires_grad else None,
                     grad_fn_name = "<MulBackward>" if requires_grad else None)    

        if requires_grad:
            out._add_parents(self,val if isinstance(val,Tensor) else None)

        return out

    def __rmul__(self,val):
        return self * val

    def __truediv__(self,val):
        if isinstance(val,Tensor):
            self._check_broadcast(self,val)
            val_data = val.data
            val_requires_grad = val.requires_grad
            val_shape = val.shape
        else:
            val_data = np.array(val,dtype = self.dtype)
            val_requires_grad = False
            val_shape = None

        out = self.data / val_data

        def _div_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad / val_data
                self_grad = self._broadcast_grad_accumulate(self.shape,input_grad / val_data)

                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad

                self_grad = None

            if val_requires_grad:
                val_grad = input_grad  * -1 * (self.data / (val_data ** 2))
                val_grad = self._broadcast_grad_accumulate(val_shape,-input_grad * (self.data / (val_data ** 2)))

                if val.grad is None:
                    val.grad = val_grad
                else:
                    val.grad += val_grad

                val_grad = None

        requires_grad = self.requires_grad or val.requires_grad

        out = Tensor(out,
                     requires_grad = requires_grad,
                     grad_fn = _div_backward if requires_grad else None,
                     grad_fn_name = "<DivBackward>" if requires_grad else None)    

        if requires_grad:
            out._add_parents(self,val if isinstance(val,Tensor) else None)

        return out

    def __rtruediv__(self,val):
        return Tensor(val) / self

    def __matmul__(self,val):
        output_data = np.matmul(self.data,val.data)

        def _matmul_backward(input_grad):
            if self.requires_grad:
                self_grad = np.matmul(input_grad,val.data.T)
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

            if val.requires_grad:
                val_grad = np.matmul(self.data.T,input_grad)
                if val.grad is None:
                    val.grad = val_grad
                else:
                    val.grad += val_grad
                val_grad = None

        requires_grad = self.requires_grad or val.requires_grad
        out = Tensor(output_data,
                     requires_grad = requires_grad,
                     grad_fn = _matmul_backward if requires_grad else None,
                     grad_fn_name = "<MatMulBackward>" if requires_grad else None)    

        if requires_grad:
            out._add_parents(self,val)

        return out

    ########################
    ### UNARY OPERATIONS ###
    ########################

    def __pow__(self,exponent):
        out = self.data ** exponent

        def _pow_backward(input_grad):
            self_grad = input_grad * (exponent * self.data**(exponent-1))

            if self.grad is None:
                self.grad = self_grad
            else:
                self.grad += self_grad
            self_grad = None

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

        out = Tensor(out,
                     requires_grad= requires_grad,
                     grad_fn= _pow_backward if requires_grad else None,
                     grad_fn_name= "<PowBackward>" if requires_grad else None)

        if requires_grad:
            out._add_parents(self)
        return out

    def exp(self):
        out = np.exp(self.data)

        def _exp_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad * out
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

        out = Tensor(
            out,
            requires_grad= requires_grad,
            grad_fn= _exp_backward if requires_grad else None,
            grad_fn_name= "<ExpBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        return out

    def log(self):
        out = np.log(self.data)

        def _log_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad * ( 1 / self.data)

                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad = self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out,
            requires_grad= requires_grad,
            grad_fn= _log_backward if requires_grad else None,
            grad_fn_name= "<LogBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        return out

    def abs(self):
        out = np.abs(self.data)

        def _abs_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad * np.sign(self.data)

                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out,
            requires_grad= requires_grad,
            grad_fn= _abs_backward if requires_grad else None,
            grad_fn_name= "<AbsBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)
        return out

    def clamp(self,min_value = None, max_val = None):
        out = np.clip(self.data,min_value,max_val)

        def _clamp_backward(input_grad):
            if self.requires_grad:
                mask = (self.data >= (min_value if min_value is not None else -np.inf)) & \
                (self.data <= (max_val if max_val is not None else np.inf))
                self_grad = input_grad * mask
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(out,
                     requires_grad= requires_grad,
                     grad_fn= _clamp_backward if requires_grad else None,
                     grad_fn_name= "<ClampBackward>" if requires_grad else None)

        if requires_grad:
            out._add_parents(self)
        return out
    
    def sqrt(self):
        if (self<0).any():
            RuntimeWarning("sqrt Operation received negative values, which will produce Nan")

        out = np.sqrt(self.data)

        def _sqrt_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad * (1/ (2 * np.sqrt(self.data)))
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out,
            requires_grad= requires_grad,
            grad_fn= _sqrt_backward if requires_grad else None,
            grad_fn_name= "<SqrtBackward>" if requires_grad else None
        )

        print(self)

        if requires_grad:
            out._add_parents(self)

        return out

    def sin(self):
        out = np.sin(self.data)

        def _sin_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad * np.cos(self.data)
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out,
            requires_grad= requires_grad,
            grad_fn= _sin_backward if requires_grad else None,
            grad_fn_name= "<SinBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        return out

    def cos(self):
        out = np.cos(self.data)

        def _cos_backward(input_grad):
            self_grad = input_grad * (-np.sin(self.data))
            if self.grad is None:
                self.grad = self_grad
            else:
                self.grad = self_grad
            self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out,
            requires_grad= requires_grad,
            grad_fn= _cos_backward if requires_grad else None,
            grad_fn_name= "<CosBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)
        return out

    def tan(self):
        out = np.tan(self.data)

        def _tan_backward(input_grad):
            self_grad = input_grad * ( 1 / np.cos(self.data)**2)

            if self.grad is None:
                self.grad = self_grad
            else:
                self.grad += self_grad

            self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out,
            requires_grad= requires_grad,
            grad_fn= _tan_backward if requires_grad else None,
            grad_fn_name= "<TanBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        return out

    #######################
    ### COMPARISION OPS ###
    #######################

    def _compare(self,other,op):
        if isinstance(other,Tensor):
            other_data = other.data
        else:
            other_data = other

        return Tensor(op(self.data,other_data),requires_grad=False)

    def __eq__(self,other):
        return self._compare(other, lambda a, b: a == b)

    def __ne__(self, other):
        return self._compare(other, lambda a, b: a != b)

    def __lt__(self,other):
        return self._compare(other, lambda a, b : a < b)

    def __le__(self,other):
            return self._compare(other, lambda a, b : a <= b)

    def __gt__(self,other):
            return self._compare(other, lambda a, b : a > b)

    def __ge__(self,other):
            return self._compare(other, lambda a, b : a >= b)

    def any(self):
        return np.any(self.data)

    #######################################
    ### RESHAPING OPERATIONS ###
    #######################################

    
    def transpose(self,dim1,dim2):
        out_data = self.data.swapaxes(dim1,dim2)

        def _transpose_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad.swapaxes(dim1,dim2)

                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _transpose_backward if requires_grad else None,
            grad_fn_name= "<TransposeBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        return out

    def permute(self,*dims):
        out_data = np.transpose(self.data,axes = dims)

        def _permute_backward(input_grad):
            if self.requires_grad:
                inv_dims = np.argsort(dims)
                self_grad = np.transpose(input_grad, axes = inv_dims)
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad = self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _permute_backward if requires_grad else None,
            grad_fn_name= "<PermuteBackward>" if requires_grad else None
        )
        if requires_grad:
            out._add_parents(self)

        return out

    def reshape(self,*shape):
        out_data = self.data.reshape(*shape)

        def _reshape_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad.reshape(self.data.shape)
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _reshape_backward if requires_grad else None,
            grad_fn_name= "<ReshapeBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        return out

    def flatten(self,start_dim=0,end_dim=1):
        if end_dim < 0:
            end_dim = self.data.ndim + end_dim
        if start_dim<0:
            start_dim = self.data.ndim  + start_dim

        if start_dim == 0 and end_dim == self.data.ndim -1:
            new_shape = (-1,)
        else:
            new_shape = (
                self.data.shape[:start_dim] +
                (int(np.prod(self.data.shape[start_dim:end_dim+1])),) + 
                self.data.shape[end_dim+1:]
            )

        out_data = self.data.reshape(new_shape)

        def _flatten_backward(input_grad):
            if self.requires_grad:
                self_grad = input_grad.reshape(self.data.shape)
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()
        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _flatten_backward if requires_grad else None,
            grad_fn_name= "<FlattenBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        return out

    
    def unsqueeze(self, dim=0):
        out_data = np.expand_dims(self.data , axis = dim)

        def _unsqueeze_backward(input_grad):
            if self.requires_grad:
                grad = input_grad.sum(axis = dim)
                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad += grad
                grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _unsqueeze_backward if requires_grad else None,
            grad_fn_name= "<UnsqueezeBackward>" if requires_grad else None
        )   
        if requires_grad:
            out._add_parents(self)

        return out

    def squeeze(self,dim=None):
        shape = list(self.shape)

        if dim is None:
            out_shape = [s for s in shape if s!=1]
        else:
            if shape[dim]!=1:
                raise ValueError(f"cannot squeeze dimension {dim} of size {shape[dim]}")
            out_shape = shape[:dim] + shape[dim+1:]

        out_data = self.data.reshape(out_shape)

        def _squeeze_backward(input_grad):
            if self.requires_grad:
                if dim is None:
                    grad = input_grad.reshape(shape)
                else:
                    grad = np.expand_dims(input_grad,axis = dim)

                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = grad

                grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _squeeze_backward if requires_grad else None,
            grad_fn_name= "<SqueezeBackward" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)
        return out

    ############################
    ### REDUCTION OPERATIONS ###
    ############################
    def sum(self, dim = None, keepdims = False):
        out_data = self.data.sum(axis = dim, keepdims=keepdims)

        def _sum_backward(input_grad):
            if self.requires_grad:
                self_grad = np.broadcast_to(input_grad,self.shape)
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.graad += self_grad

                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _sum_backward() if requires_grad else None,
            grad_fn_name= "<SumBackward>" if requires_grad else None
        )
        if requires_grad:
            out._add_parents(self)
        return out

    def cumsum(self,dim=None):
        out_data = self.data.cumsum(axis=dim)

        def _cumsum_backward(input_grad):
            if self.requires_grad:
                grad_reversed = np.flip(input_grad,axis = dim)
                grad_input = np.cumsum(grad_reversed,axis = dim)
                grad_input = np.flip(grad_input, axis = dim)

                if self.grad is None:
                    self.grad = grad_input
                else:
                    self.grad += grad_input

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _cumsum_backward if requires_grad else None,
            grad_fn_name= "<CumsumBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)
        return out

    def mean(self, dim = None, keepdims = False):
        if dim is None:
            dim = tuple(range(len(self.shape)))

        out_data = self.data.mean(axis = dim, keepdims = keepdims)

        def _mean_backward(input_grad):
            if self.requires_grad:
                dims = dim if isinstance(dim,tuple) else (dim,)
                num_vals_averaged = np.prod([self.shape[d] for d in dims])

                self_grad = np.broadcast_to(input_grad,self.shape) / num_vals_averaged
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _mean_backward if requires_grad else None,
            grad_fn_name= "<MeanBackward>" if requires_grad else None
        )    

        if requires_grad:
            out._add_parents(self)

        return out

    def var(self,dim = None, keepdims = False):
        if dim is None:
            dim = list(range(len(self.shape)))

        mean_vals = self.data.mean(axis=dim,keepdims =  keepdims)
        var_vals = ((self.data-mean_vals) ** 2).mean(axis =dim,keepdims=keepdims)

        def _var_backward(input_grad):
            if self.requires_grad:
                input_grad_broadcast = np.broadcast_to(input_grad,self.shape)

                dims = dim if issubclass(dim,tuple) else (dim,)
                num_vals_reduces = np.prod([self.shape[d] for d in dims])

                centered = self.data - mean_vals
                self_grad = 2.0 * centered * input_grad_broadcast

                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            var_vals,
            requires_grad= requires_grad,
            grad_fn= _var_backward if requires_grad else None,
            grad_fn_name= "<VarBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        return out

    def max(self,dim = None, keepdims = False):
        if dim is None:
            dim = list(range(len(self.shape)))

        out_data = self.data.max(axis=dim,keepdims = keepdims)

        def _max_backward(input_grad):
            if self.requires_grad:
                grad = np.zeros_like(self.data,dtype = self.data.dtype)

            if dim is not None and not keepdims:
                input_grad = np.expand_dims(input_grad,dim)

            input_grad = input_grad * np.ones_like(self.data,dtype = self.data.dtype)

            mask = (self.data == (out_data if keepdims else np.expand_dims(out_data,dim)))
            grad += input_grad * mask

            if self.grad is None:
                self.grad = grad
            else:
                self.grad += grad

            grad = None

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _max_backward if requires_grad else None,
            grad_fn_name= "<MaxBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)
        return out

    def argmax(self,dim=-1):
        out_data = self.data.argmax(axis=dim)

        def _argmax_backward(input_grad):
            return np.zeros_like(self.data,dtype = self.data.dtype)

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _argmax_backward if requires_grad else None,
            grad_fn_name= "<ArgmaxBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)
        return out

    ###########
    ### OPS ###
    ###########

    def masked_fill(self,mask,value):
        out_data = np.where(mask.data,value,self.data)

        def _masked_fill_backward(input_grad):
            if self.requires_grad:
                grad = np.where(mask.data,0,input_grad)
                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad += grad
        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _masked_fill_backward if requires_grad else None,
            grad_fn_name= "<MaskedFillBackward>" if requires_grad else None
        )
        if requires_grad:
            out._add_parents(self)
        return out

    def sort(self,dim=-1,descending = False):
        sorted_indices = np.argsort(self.data,axis = dim)
        if descending:
            sorted_indices = np.flip(self.sort,axis = dim)

        out_data = np.take_along_axis(self.data,sorted_indices,axis = dim)

        def _sort_backward(input_grad):
            inv_indices = np.argsort(sorted_indices, axis = dim)
            input_grad = np.take_along_axis(input_grad, inv_indices, axis = dim)
            if self.grad is None:
                self.grad = input_grad
            else:
                self.grad += input_grad

        requires_grad = self.requires_grad and self.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn = _sort_backward if requires_grad else None,
            grad_fn_name= "<SortBackward>" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)

        indices_tensor = Tensor(sorted_indices, requires_grad= False)
        return indices_tensor

    def argsort(self,dim = -1, descending = False):
        sorted_indices = np.argsort(self.data,axis = dim)
        if descending:
            sorted_indices = np.flip(self.data,axis = dim)

        def _argsort_backward(input_grad):
            return np.zeros_like(self.data,dtype = self.data.dtype)

        requires_grad = self.requires_grad and self.build_graph_enabled()
        out = Tensor(
            sorted_indices,
            requires_grad= requires_grad,
            grad_fn = _argsort_backward if requires_grad else None,
            grad_fn_name= "<ArgsortBackward>" if requires_grad else None,
            dtype = "int32"
        )

        if requires_grad:
            out._add_parents(self)

        return out

    def item(self):
        if self.data.size !=1:
            raise ValueError("Only One element tensors can be converted to a Python Scalar")
        return self.data.flatten()[0].item()

    def astype(self,dtype,copy = False):
        self.data = self.data.astype(dtype,copy = copy)
        return self

    def contiguous(self):
        self.data = np.ascontiguousarray(self.data,dtype = self.data.dtype)
        return self

    def detach(self):
        detached = Tensor(
            self.data,
            requires_grad= False,
            grad_fn = None,
            grad_fn_name= None
        )
        return detached

    def clone(self):
        clone = Tensor(
            self.data.copy(),
            requires_grad= self.requires_grad,
            grad_fn= self.grad_fn,
            grad_fn_name= self.grad_fn_name,
        )
        return clone

    def __len__(self):
        return self.shape[0]


    ######################
    ### TENSOR FACTORY ###
    ######################
    
    

    
    
        
        

            





