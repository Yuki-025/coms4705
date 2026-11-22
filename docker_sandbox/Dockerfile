
FROM python:3.11-slim

RUN pip install --no-cache-dir sympy

RUN useradd --create-home --uid 10001 sandboxuser

USER sandboxuser

WORKDIR /home/sandboxuser

CMD ["python", "-I", "-c", "print('Sandbox ready')"]
