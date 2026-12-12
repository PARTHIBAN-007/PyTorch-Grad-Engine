from tensor import Tensor


a = Tensor([1,2],requires_grad = True)
b = Tensor([3,4],requires_grad = True)
print(f"Addition: {a + b}")
print(f"Subtraction: {a - b}")
print(f"Multiplication: {a * b}")
print(f"Division: {a / b}")

b = 2
print(f"Addition: {a + b}")
print(f"Addition: {b + a}")
print(f"Subtraction: {a - b}")
print(f"Subtraction: {b - a}")
print(f"Multiplication: {a*b}")
print(f"Multiplication: {b*a}")
print(f"Division: {a/b}")
print(f"Division: {b/a}")

mat_a = Tensor([[1,2],[3,4]],requires_grad = True)
mat_b = Tensor([[5,6],[7,8]],requires_grad = True)
print(mat_a @ mat_b)