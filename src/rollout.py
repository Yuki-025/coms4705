
TOOL_INSTRUCTION = """
You are a math problem-solving assistant with access to Python.

You may use Python to calculate intermediate results.

To call Python, write:
<code>
print(1 + 2)
</code>

The interpreter will respond with:
<interpreter>3</interpreter>

After receiving the interpreter result, continue solving
the problem using the actual tool output.

Your final answer MUST be written in LaTeX boxed format,
for example: \\boxed{123}.

Do not use Markdown code fences for tool calls.
Do not invent interpreter outputs.
Do not repeat completed code blocks.
"""


from dataclasses import dataclass
from typing import Optional
try:
    from transformers import StoppingCriteria, StoppingCriteriaList
except ImportError:
    class StoppingCriteria:
        """Placeholder for local tests without transformers."""
        pass

    class StoppingCriteriaList(list):
        """Placeholder for local tests without transformers."""
        pass


@dataclass
class ToolRollout:
    """
    Stores a tool-augmented model rollout.
    """

    text: str
    prompt_ids: list[int]
    response_ids: list[int]
    loss_mask: list[int]
    n_tool_calls: int
    code_ok: Optional[bool]
    finish_reason: str

    def __post_init__(self):
        # Each response token must have a loss mask value.
        if len(self.response_ids) != len(self.loss_mask):
            raise ValueError(
                "response_ids and loss_mask must have "
                "the same length"
            )

        # Valid mask values are 0 and 1.
        if any(x not in (0, 1) for x in self.loss_mask):
            raise ValueError(
                "loss_mask must contain only 0 or 1"
            )

        if self.n_tool_calls < 0:
            raise ValueError(
                "n_tool_calls cannot be negative"
            )

        if self.finish_reason not in ("stop", "length"):
            raise ValueError(
                "finish_reason must be 'stop' or 'length'"
            )


import re
def extract_code(text: str) -> str | None:
    """
    Extract Python code from <code>...</code>.
    """
    match = re.search(
        r"<code>(.*?)</code>",
        text,
        flags=re.DOTALL
    )

    if match is None:
        return None

    return match.group(1).strip()


def format_tool_result(output: str) -> str:
    """
    Format the tool result for model continuation.
    """
    return f"<interpreter>{output}</interpreter>"



from typing import Callable


def run_mock_tool_rollout(
    generated_parts: list[str],
    tool_runner: Callable[[str], dict],
) -> dict:
    """
    Simulate a tool-augmented rollout.

    This function does NOT run a real language model.
    It is intended for testing the control flow.
    """

    full_text = ""
    n_tool_calls = 0
    code_ok = None

    for part in generated_parts:
        full_text += part

        code = extract_code(part)

        if code is None:
            continue

        result = tool_runner(code)
        n_tool_calls += 1
        code_ok = result["success"]

        output = (
            result["stdout"]
            if result["success"]
            else result["stderr"]
        )

        full_text += format_tool_result(output)

    return {
        "text": full_text,
        "n_tool_calls": n_tool_calls,
        "code_ok": code_ok,
    }


class TokenRecorder:
    """
    Record generated tokens and their loss masks.

    1 = model-generated token
    0 = tool-inserted token
    """

    def __init__(self, prompt_ids: list[int]):
        self.prompt_ids = list(prompt_ids)
        self.response_ids = []
        self.loss_mask = []

    def add_model_tokens(self, token_ids: list[int]):
        """Record original model-generated token IDs."""
        self.response_ids.extend(token_ids)
        self.loss_mask.extend([1] * len(token_ids))

    def add_tool_tokens(self, token_ids: list[int]):
        """Record token IDs inserted by the tool."""
        self.response_ids.extend(token_ids)
        self.loss_mask.extend([0] * len(token_ids))

    def get_full_ids(self) -> list[int]:
        """Return the entire model context."""
        return self.prompt_ids + self.response_ids

    def validate(self):
        assert len(self.response_ids) == len(self.loss_mask)
        assert all(x in (0, 1) for x in self.loss_mask)
        return True




class StopOnCodeClose(StoppingCriteria):
    """
    Stop only when a newly generated </code>
    closes an open <code> block.

    initial_in_code=True means the prompt already
    contains an unfinished <code> block.
    """

    def __init__(
        self,
        tokenizer,
        prompt_length: int,
        initial_in_code: bool = False,
    ):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.initial_in_code = initial_in_code

    def completed_code(self, generated_ids):
        text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=False,
        )

        in_code = self.initial_in_code

        for match in re.finditer(
            r"<code>|</code>", text
        ):
            if match.group() == "<code>":
                in_code = True

            elif in_code:
                return True

        return False

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids[:, self.prompt_length:]

        results = [
            self.completed_code(ids.tolist())
            for ids in generated
        ]

        return input_ids.new_tensor(
            results,
            dtype=__import__("torch").bool,
        )




def generate_hf_segment(
    llm,
    input_ids: list[int],
    max_new_tokens: int = 128,
    stop_on_code: bool = False,
    initial_in_code: bool = False,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> tuple[list[int], str]:
    """
    Generate one segment using HFEngine.

    Returns:
        generated_ids:
            Original token IDs generated by the model.

        reason:
            "tool"   - a complete code block was generated
            "stop"   - the model generated EOS
            "length" - generation reached its token limit
    """

    # 1. Validate inputs
    if not input_ids:
        raise ValueError("input_ids cannot be empty")

    if max_new_tokens <= 0:
        raise ValueError(
            "max_new_tokens must be positive"
        )

    if temperature < 0:
        raise ValueError(
            "temperature cannot be negative"
        )

    if not 0 < top_p <= 1:
        raise ValueError(
            "top_p must be between 0 and 1"
        )

    # 2. Get HFEngine components
    torch = llm.torch
    model = llm.model
    tokenizer = llm.tok

    device = next(model.parameters()).device

    # 3. Convert token IDs to tensors
    inputs = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.ones_like(inputs)

    # 4. Set stopping criteria
    stopping_criteria = StoppingCriteriaList()
    code_stopper = None

    if stop_on_code:
        code_stopper = StopOnCodeClose(
            tokenizer=tokenizer,
            prompt_length=len(input_ids),
            initial_in_code=initial_in_code,
        )

        stopping_criteria.append(code_stopper)

    # 5. Prepare generation parameters
    generation_kwargs = {
        "input_ids": inputs,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "stopping_criteria": stopping_criteria,
        "return_dict_in_generate": True,
    }

    if temperature > 0:
        generation_kwargs.update(
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
    else:
        generation_kwargs.update(
            do_sample=False,
        )

    # 6. Generate with the model
    with torch.inference_mode():
        outputs = model.generate(
            **generation_kwargs
        )

    # 7. Extract original generated token IDs
    generated_ids = outputs.sequences[
        0, inputs.shape[1]:
    ].tolist()

    # 8. Find EOS token IDs
    eos_ids = model.generation_config.eos_token_id

    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    if eos_ids is None:
        eos_ids = []
    elif isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    # 9. Determine why generation stopped
    completed_code = (
        code_stopper is not None
        and code_stopper.completed_code(generated_ids)
    )

    if generated_ids and generated_ids[-1] in eos_ids:
        reason = "stop"

    elif completed_code:
        reason = "tool"

    else:
        reason = "length"

    return generated_ids, reason




import re



def generate_with_tool(
    llm,
    prompts,
    sampling_params,
    lora_request=None,
    *,
    tool_runner=None,
    max_tool_calls=2,
) -> list[list[ToolRollout]]:
    """Generate HF tool rollouts with an explicitly provided tool runner.

    One outer list per prompt, one ToolRollout per sample. The injected tool
    must be a test double or a separately secured execution service.
    The local subprocess sandbox is NOT safe for model-generated code.
    """
    if not getattr(llm, "is_hf", False):
        raise NotImplementedError("This implementation supports HFEngine only")
    if lora_request is not None:
        raise ValueError("Use llm.set_adapter() for HFEngine before generating")
    if sampling_params.n < 1 or sampling_params.max_tokens < 1:
        raise ValueError("n and max_tokens must be positive")
    if sampling_params.n > 1 and sampling_params.temperature <= 0:
        raise ValueError("For n > 1, use temperature > 0")
    if max_tool_calls < 0:
        raise ValueError("max_tool_calls cannot be negative")

    tokenizer = llm.tok
    all_rollouts = []
    for prompt in prompts:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_ids:
            raise ValueError("Prompt cannot be empty")
        group = []
        for _ in range(sampling_params.n):
            recorder = TokenRecorder(prompt_ids)
            n_tool_calls = 0
            code_ok = None
            finish_reason = "length"
            last_executed_close_end = 0

            while True:
                remaining = sampling_params.max_tokens - len(recorder.response_ids)
                if remaining <= 0:
                    break

                before_text = tokenizer.decode(
                    recorder.get_full_ids(), skip_special_tokens=False
                )
                # The prompt may intentionally contain a trailing <code> prefix.
                initial_in_code = (
                    before_text.rfind("<code>") >= 0
                    and before_text.rfind("<code>") > before_text.rfind("</code>")
                )

                segment_ids, reason = generate_hf_segment(
                    llm,
                    recorder.get_full_ids(),
                    max_new_tokens=remaining,
                    stop_on_code=True,
                    initial_in_code=initial_in_code,
                    temperature=sampling_params.temperature,
                    top_p=sampling_params.top_p,
                )
                if not segment_ids:
                    break  # defensive: avoid an infinite generation loop
                recorder.add_model_tokens(segment_ids)
                if reason == "stop":
                    finish_reason = "stop"
                    break
                if reason != "tool":
                    break

                context = tokenizer.decode(
                    recorder.get_full_ids(), skip_special_tokens=False
                )
                close_pos = context.rfind("</code>")
                if close_pos < 0:
                    break
                close_end = close_pos + len("</code>")
                # Only act on a new closing tag from this segment.
                if close_end <= len(before_text) or close_end <= last_executed_close_end:
                    break
                # If the closing token included extra content, do not run a
                # tool on an ambiguous model-generated continuation.
                if context[close_end:].strip():
                    break
                open_pos = context.rfind(
                    "<code>", last_executed_close_end, close_pos
                )
                if open_pos < 0:
                    break  # orphan </code>, not another tool request
                code = context[open_pos + len("<code>"):close_pos].strip()
                if not code or n_tool_calls >= max_tool_calls:
                    break
                if tool_runner is None:
                    raise RuntimeError(
                        "Provide a fake tool_runner or a securely isolated execution service"
                    )

                result = tool_runner(code)
                if not isinstance(result, dict) or "success" not in result:
                    raise ValueError("tool_runner must return a dict containing success")
                n_tool_calls += 1
                code_ok = bool(result["success"])
                last_executed_close_end = close_end
                output = result.get("stdout", "") if code_ok else result.get("stderr", "")

                # This neutral instruction contains NO gold answer.
                # All injected tokens, including the instruction, get mask=0.
                
                guidance = (
                    "The Python tool has finished. "
                    "Use the interpreter output above to answer the question. "
                    "Your final answer MUST use LaTeX boxed format: "
                    "\\boxed{number}. "
                    "For example, if the result is 123, write "
                    "\\boxed{123}. "
                    "Do not output only the number. "
                    "Do not repeat completed code blocks.\n"
                )

                tool_text = (
                    "\n" + format_tool_result(str(output).strip())
                    + "\n" + guidance
                )
                tool_ids = tokenizer.encode(tool_text, add_special_tokens=False)
                remaining = sampling_params.max_tokens - len(recorder.response_ids)
                if len(tool_ids) >= remaining:
                    # Do not insert a partial tool response.
                    break
                recorder.add_tool_tokens(tool_ids)

            recorder.validate()
            response_text = tokenizer.decode(
                recorder.response_ids, skip_special_tokens=True
            )
            prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
            if prompt_text.rstrip().endswith("<code>"):
                # Evaluation-only display: forced prefix stays in prompt_ids.
                response_text = "<code>\n" + response_text
            group.append(ToolRollout(
                text=response_text,
                prompt_ids=list(recorder.prompt_ids),
                response_ids=list(recorder.response_ids),
                loss_mask=list(recorder.loss_mask),
                n_tool_calls=n_tool_calls,
                code_ok=code_ok,
                finish_reason=finish_reason,
            ))
        all_rollouts.append(group)
    return all_rollouts


def evaluation_generate_fn(llm, prompts, sampling_params, lora_request=None, *, tool_runner=None):
    """Adapter to src.evaluate.evaluate's list[list[str]] interface."""
    return [
        [r.text for r in group]
        for group in generate_with_tool(
            llm, prompts, sampling_params, lora_request, tool_runner=tool_runner
        )
    ]
