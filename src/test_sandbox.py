
from sandbox import execute_python

# Test 1: Normal execution
print("=== Test 1: Normal Code ===")

r1 = execute_python("print(12 * 35)")
print(r1)

assert r1["success"] is True
assert r1["stdout"].strip() == "420"


# Test 2: Code with an error
print("\n=== Test 2: Error Code ===")

r2 = execute_python("print(1 / 0)")
print(r2)

assert r2["success"] is False
assert "ZeroDivisionError" in r2["stderr"]


# Test 3: Infinite loop
print("\n=== Test 3: Infinite Loop ===")

r3 = execute_python(
    "while True:\n    pass",
    timeout=1
)
print(r3)

assert r3["success"] is False
assert "timed out" in r3["stderr"]


print("\nPASS: All 3 sandbox tests passed!")
