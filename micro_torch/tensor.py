import numpy as np
import weakref

#################
### INFERENCE ###
#################

class no_grad:
    def __enter__(self):
        self.old_state = Tensor._build_graph
        Tensor._build_graph = False
        return self

    def __exit__(self, exc_type, exc, tb):
        Tensor._build_graph = self.old_state

    def __call__(self, func):
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper
    
##############
### TENSOR ###
##############

class Tensor:
    _build_graph = True

    def __init__(self,
                 data,
                 requires_grad=False,
                 grad_fn=None,
                 grad_fn_name=None,
                 dtype=None):

        self._data = np.array(data, dtype=dtype)
        self.requires_grad = requires_grad
        self.grad_fn = grad_fn
        self.grad_fn_name = grad_fn_name
        self.grad = None
        self._is_leaf = self.requires_grad and self.grad_fn is None
        self._parents = ()
        self._retain_grad = False


    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value):
        self._data = np.array(value)

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def shape(self):
        return self._data.shape

    @property
    def ndim(self):
        return self._data.ndim

    @property
    def is_leaf(self):
        return self._is_leaf

    def __repr__(self):
        data_str = np.array2string(
            self._data,
            separator=" ",
            precision=5,
            floatmode="fixed",
            max_line_width=80
        )

        lines = data_str.split("\n")
        if len(lines) > 1:
            indent = " " * len("tensor(")
            data_str = lines[0] + "\n" + "\n".join(
                indent + line for line in lines[1:]
            )

        grad_info = ""
        if self.requires_grad:
            if self.grad_fn is not None:
                grad_info = f", grad_fn={self.grad_fn_name}"
            else:
                grad_info = ", requires_grad=True"

        return f"tensor({data_str}{grad_info})"

    @classmethod
    def build_graph_enabled(cls):
        return cls._build_graph

    @staticmethod
    def _check_broadcast(a, b):
        try:
            np.broadcast_shapes(a.shape, b.shape)
        except ValueError:
            raise ValueError(
                f"Incompatible operation between {a.shape} and {b.shape}"
            )

    def _broadcast_grad_accumulate(self, x_shape, x_grad):
        while x_grad.ndim > len(x_shape):
            x_grad = np.sum(x_grad, axis=0)

        sum_axes = tuple(
            idx for idx, (x_dim, grad_dim)
            in enumerate(zip(x_shape, x_grad.shape))
            if x_dim == 1 and grad_dim != 1
        )

        if sum_axes:
            x_grad = np.sum(x_grad, axis=sum_axes, keepdims=True)

        return x_grad

    def _add_parents(self, *parents):
        self._parents += tuple(
            weakref.ref(p) for p in parents if p is not None
        )


    def retain_grad(self):
        if not self.requires_grad:
            raise RuntimeError(
                "can't retain_grad on Tensor that has requires_grad=False"
            )

        if self.is_leaf:
            return

        self._retain_grad = True

    def backward(self, grad=None, retain_graph=None):
        if not self.requires_grad:
            raise RuntimeError(
                "element does not require grad and does not have a grad_fn"
            )

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "grad must be specified for non-scalar tensors"
                )

            grad = np.ones_like(self.data)

        grad = np.asarray(grad, dtype=self.dtype)

        if grad.shape != self.shape:
            raise ValueError(
                f"Gradient shape {grad.shape} does not match tensor shape {self.shape}"
            )

        if self.grad is None:
            self.grad = grad
        else:
            self.grad += grad

        # Build topological order
        visited = set()
        topo_order = []
        stack = [(self, False)]

        while stack:
            t, processed = stack.pop()

            if processed:
                topo_order.append(t)
                continue

            if id(t) in visited:
                continue

            visited.add(id(t))
            stack.append((t, True))

            for parent_ref in t._parents or ():
                parent = parent_ref()

                if parent is not None and id(parent) not in visited:
                    stack.append((parent, False))

        for t in reversed(topo_order):
            if t.grad_fn is None or t.grad is None:
                continue

            t.grad_fn(t.grad)

        if retain_graph is None:
            retain_graph = False

        if not retain_graph:
            for t in topo_order:
                if not t.is_leaf:
                    t.grad_fn = None
                    t._parents = None

                    if not t._retain_grad:
                        t.grad = None
                    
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

        requires_grad = (self.requires_grad or val_requires_grad) and Tensor.build_graph_enabled()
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

        requires_grad = (self.requires_grad or val_requires_grad) and Tensor.build_graph_enabled()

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

        requires_grad = (self.requires_grad or val_requires_grad) and Tensor.build_graph_enabled()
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

        requires_grad = (self.requires_grad or val_requires_grad) and Tensor.build_graph_enabled()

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
                self_grad = np.matmul(input_grad,val.data.swapaxes(-1, -2))
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

            if val.requires_grad:
                val_grad = np.matmul(self.data.swapaxes(-1, -2), input_grad)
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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

        out = Tensor(
            out,
            requires_grad= requires_grad,
            grad_fn= _sqrt_backward if requires_grad else None,
            grad_fn_name= "<SqrtBackward>" if requires_grad else None
        )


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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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
            if self.requires_grad:
                self_grad = input_grad * (-np.sin(self.data))
                if self.grad is None:
                    self.grad = self_grad
                else:
                    self.grad += self_grad
                self_grad = None

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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


    def __getitem__(self, idx):
        if isinstance(idx, Tensor):
            idx = idx._data

        elif isinstance(idx, (list, tuple)):
            idx = tuple(
                i._data if isinstance(i, Tensor)
                else np.asarray(i, dtype=np.int64) if isinstance(i, list)
                else i
                for i in idx
            )

        out_data = self._data[idx]
        

        def _index_backward(input_grad):

            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data, dtype=self.data.dtype)

                np.add.at(getattr(self.grad, "_array", self.grad), idx, getattr(input_grad, "_array", input_grad))

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()
        out = Tensor(out_data,
                    requires_grad=requires_grad,
                    grad_fn=_index_backward if requires_grad else None,
                    grad_fn_name="<IndexBackward>" if requires_grad else None,
                    )
        
        if requires_grad:
            out._add_parents(self)

        return out
    
    def __setitem__(self, idx, value):
        if isinstance(idx, Tensor):
            idx = idx.data

        if isinstance(idx, (list, tuple)):
            idx = tuple(
                (i.data.astype(self.xp.int64) if isinstance(i, Tensor) else self.xp.array(i, dtype=self.xp.int64))
                if isinstance(i, (list, Tensor)) else i
                for i in idx
            )

        if isinstance(value, Tensor):
            value = value.data

        self.data[idx] = value

    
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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()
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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

        out = Tensor(
            out_data,
            requires_grad= requires_grad,
            grad_fn= _squeeze_backward if requires_grad else None,
            grad_fn_name= "<SqueezeBackward" if requires_grad else None
        )

        if requires_grad:
            out._add_parents(self)
        return out


    def chunk(input, chunks, dim=0):
        size = input.shape[dim]
        if size % chunks != 0:
            raise ValueError(f"Cannot split dimension {dim} of size {size} into {chunks} equal chunks")
        
        chunk_size = size // chunks
        out_tensors = []
        shared = {"grad_buffer": None}

        for i in range(chunks):
            start, end = i * chunk_size, (i + 1) * chunk_size

            idx = [slice(None)] * input.ndim
            idx[dim] = slice(start, end)
            idx = tuple(idx)
            slice_data = input.data[idx]

            def _chunk_backward(input_grad, start=start, end=end, idx=idx):
                if input.requires_grad:
                    if input.grad is None:
                        shared["grad_buffer"] = np.zeros_like(input.data, dtype=input.data.dtype)
                        input.grad = shared["grad_buffer"]

                    grad_slice_shape = list(input.shape)
                    grad_slice_shape[dim] = end - start
                    grad_slice = getattr(input_grad, "_array", input_grad).reshape(grad_slice_shape)

                    grad_view = getattr(input.grad, "_array", input.grad)[idx]

                    if input.grad is shared["grad_buffer"]:
                        grad_view[...] = grad_slice
                    else:
                        grad_view += grad_slice

            requires_grad = input.requires_grad and Tensor.build_graph_enabled()
            out = Tensor(
                slice_data,
                requires_grad=requires_grad,
                grad_fn=_chunk_backward if requires_grad else None,
                grad_fn_name="<ChunkBackward>" if requires_grad else None,
            )

            if requires_grad:
                out._add_parents(input)
            out_tensors.append(out)

        return out_tensors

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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
            dim = tuple(range(len(self.shape)))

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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
        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()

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

        requires_grad = self.requires_grad and Tensor.build_graph_enabled()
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

def zeros(*shape, dtype=float, requires_grad=False):
    return Tensor(np.zeros(*shape, dtype=dtype), requires_grad=requires_grad)

def ones(*shape, dtype=float, requires_grad=False):
    return Tensor(np.ones(*shape, dtype=dtype), requires_grad=requires_grad)

def empty(*shape, dtype=float, requires_grad=False):
    return Tensor(np.empty(*shape, dtype=dtype), requires_grad=requires_grad)

def full(*shape, fill_value, dtype=float, requires_grad=False):
    return Tensor(np.full(*shape, fill_value, dtype=dtype), requires_grad=requires_grad)



def arange(start, end=None, step=1, *, dtype=None, requires_grad=False):
    if end is None:
        start, end = 0, start
    return Tensor(np.arange(start, end, step, dtype=dtype), requires_grad=requires_grad)

def linspace(start, end, num=50, dtype=None, requires_grad=False):
    return Tensor(np.linspace(start, end, num, dtype=dtype), requires_grad=requires_grad)


def eye(N, M=None, k=0, dtype=float, requires_grad=False):
    return Tensor(np.eye(N, M=M, k=k, dtype=dtype), requires_grad=requires_grad)

def tril(x, k=0, requires_grad=False):
    return Tensor(np.tril(x.data, k=k), requires_grad=requires_grad)


def randn(*shape, dtype=float, requires_grad=False):
    return Tensor(np.random.randn(*shape).astype(dtype), requires_grad=requires_grad)


def rand(*shape, dtype=float, requires_grad=False):
    return Tensor(np.random.rand(*shape).astype(dtype), requires_grad=requires_grad)


def randint(low, high=None, size=None, dtype=int, requires_grad=False):
    return Tensor(np.random.randint(low, high, size=size, dtype=dtype), requires_grad=requires_grad)


# Like factories

def randn_like(tensor, dtype=None, requires_grad=False):
    return Tensor(
        np.random.randn(*tensor.shape).astype(dtype or tensor.dtype), requires_grad=requires_grad)


def rand_like(tensor, dtype=None, requires_grad=False):
    return Tensor(
        np.random.rand(*tensor.shape).astype(dtype or tensor.dtype), requires_grad=requires_grad)


def zeros_like(tensor, dtype=None, requires_grad=False):
    return Tensor(np.zeros_like(tensor.data, dtype=dtype), requires_grad=requires_grad)


def ones_like(tensor, dtype=None, requires_grad=False):
    return Tensor(np.ones_like(tensor.data, dtype=dtype), requires_grad=requires_grad)


def empty_like(tensor, dtype=None, requires_grad=False):
    return Tensor(np.empty_like(tensor.data, dtype=dtype), requires_grad=requires_grad)


def full_like(tensor, fill_value, dtype=None, requires_grad=False):
    return Tensor(np.full_like(tensor.data, fill_value, dtype=dtype), requires_grad=requires_grad)
        
        

            





