
from src.sandbox import execute_python


# Test 1: Normal execution
print("===== TEST 1 =====")
result = execute_python("print(12 * 35)")
print(result)


# Test 2: Python error
print("\n===== TEST 2 =====")
result = execute_python("print(1 / 0)")
print(result)


# Test 3: Infinite loop
print("\n===== TEST 3 =====")
result = execute_python(
    "while True: pass",
    timeout=2
)
print(result)
