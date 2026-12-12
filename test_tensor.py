from tensor import Tensor


# a = Tensor([1,2,3,4,5],requires_grad = True)
# b = Tensor([3,4],requires_grad = True)
# print(f"Addition: {a + b}")
# print(f"Subtraction: {a - b}")
# print(f"Multiplication: {a * b}")
# print(f"Division: {a / b}")

# b = 2
# print(f"Addition: {a + b}")
# print(f"Addition: {b + a}")
# print(f"Subtraction: {a - b}")
# print(f"Subtraction: {b - a}")
# print(f"Multiplication: {a*b}")
# print(f"Multiplication: {b*a}")
# print(f"Division: {a/b}")
# print(f"Division: {b/a}")

# mat_a = Tensor([[1,2],[3,4]],requires_grad = True)
# mat_b = Tensor([[5,6],[7,8]],requires_grad = True)
# print(mat_a @ mat_b)


# # Unary Operations
# a = Tensor([1,2,3,4,5],requires_grad = True)
# print(f"Pow: {a**2}")
# print(f"Exp: {a.exp()}")
# print(f"Log: {a.log()}")
# print(f"Sqrt: {a.log()}")

# a = Tensor([-1,0,1,2,3,4,5],requires_grad = True)
# print(f"Abs: {a.abs()}")
# print(f"Clamp Range: [1,3]: {a.clamp(1,3)} ")
# print(f"Sin: {a.sin()}")
# print(f"Cos: {a.cos()}")
# print(f"Tan: {a.tan()}")

mat_a = Tensor([[1,2,3],[4,5,6]],requires_grad = True)
print(mat_a)
print(f"Transpose: {mat_a.transpose(0,1)}")
print(f"Reshape: {mat_a.reshape((3,2))}")
a = mat_a.flatten()
print(f"Flatten: {a}")
a = a.unsqueeze(0)
print(f"Unsqueeze: {a.shape}")
a = a.squeeze(0)
print(f"squeeze: {a.shape}")


