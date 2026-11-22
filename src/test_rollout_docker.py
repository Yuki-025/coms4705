
from types import SimpleNamespace

import rollout
from sandbox import execute_python


# 1. A simple tokenizer for testing
class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


# 2. Mock model interface
class FakeLLM:
    is_hf = True
    tok = CharTokenizer()


llm = FakeLLM()


# 3. Simulate model generation
def fake_generate(llm, input_ids, **kwargs):
    context = llm.tok.decode(input_ids)

    if "<interpreter>" in context:
        answer = "The answer is \\boxed{420}."
        return llm.tok.encode(answer), "stop"

    code = "print(12 * 35)</code>"
    return llm.tok.encode(code), "tool"


# 4. Replace model generation, NOT the tool
rollout.generate_hf_segment = fake_generate


# 5. Generation settings
sampling_params = SimpleNamespace(
    n=1,
    temperature=0.0,
    top_p=1.0,
    max_tokens=500,
)


# 6. Run rollout with REAL Docker execution
results = rollout.generate_with_tool(
    llm,
    ["Question: 12 * 35\n<code>"],
    sampling_params,
    tool_runner=execute_python,
    max_tool_calls=1,
)


# 7. Inspect results
r = results[0][0]

print("=== Full Rollout ===")
print(r.text)

print("\n=== Tool Information ===")
print("Tool calls:", r.n_tool_calls)
print("Code success:", r.code_ok)
print("Finish reason:", r.finish_reason)

print("\n=== Token Information ===")
print("Response tokens:", len(r.response_ids))
print("Loss mask length:", len(r.loss_mask))
print("Model tokens:", r.loss_mask.count(1))
print("Tool tokens:", r.loss_mask.count(0))


# 8. Validate
assert r.n_tool_calls == 1
assert r.code_ok is True
assert "\\boxed{420}" in r.text
assert "<interpreter>420</interpreter>" in r.text
assert len(r.response_ids) == len(r.loss_mask)
assert r.loss_mask.count(0) > 0

print("\nPASS: Docker + Rollout integration!")
