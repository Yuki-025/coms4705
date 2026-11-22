

TOOL_INSTRUCTION = r"""
You are a mathematical reasoning assistant with access
to a Python interpreter.

For this experiment, solve every problem using the
Python interpreter, even if the arithmetic is simple.

Follow this exact workflow:

1. Identify the quantities and required calculation.
2. Write executable Python code inside
   <code> and </code> tags.
3. The interpreter will execute the code and return
   its output inside <interpreter> tags.
4. Use the interpreter result to write the final answer.

Your final answer MUST use LaTeX boxed format:
\boxed{number}

Do not omit the code block.
Do not invent interpreter output.
Do not generate <interpreter> tags yourself.
"""


FEW_SHOT_EXAMPLES = r"""
Question: What is 17 multiplied by 24?

<code>
print(17 * 24)
</code>
<interpreter>408</interpreter>
The answer is \boxed{408}.

Question: A shirt costs $80 and has a 25% discount.
What is the final price?

<code>
print(80 * (1 - 0.25))
</code>
<interpreter>60.0</interpreter>
The final price is \boxed{60}.

Question: A car travels 150 miles in 3 hours.
What is its average speed?

<code>
print(150 / 3)
</code>
<interpreter>50.0</interpreter>
The average speed is \boxed{50}.
"""


def build_tool_prompt(question: str) -> str:
    return (
        TOOL_INSTRUCTION
        + "\n"
        + FEW_SHOT_EXAMPLES
        + "\nQuestion: "
        + question
        + "\n"
    )
