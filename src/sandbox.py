
import subprocess
import sys


def execute_python(code: str, timeout: int = 5) -> dict:
    """
    Execute trusted Python code in a separate process.

    Args:
        code: Python source code to execute.
        timeout: Maximum execution time in seconds.

    Returns:
        A dictionary containing:
        - stdout: Standard output
        - stderr: Error output
        - success: Whether execution succeeded

    Note:
        This is a local prototype, NOT a secure sandbox.
        Do not execute untrusted model-generated code.
    """

    if not isinstance(code, str):
        raise TypeError("code must be a string")

    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

        return {
            "stdout": result.stdout[:10000],
            "stderr": result.stderr[:10000],
            "success": result.returncode == 0,
        }

    except subprocess.TimeoutExpired:
        return {
            "stdout": "",
            "stderr": "TimeoutError: execution timed out",
            "success": False,
        }



