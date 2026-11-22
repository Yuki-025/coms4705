
from src.rollout import ToolRollout


def test_valid_rollout():
    result = ToolRollout(
        text="The answer is 2.",
        prompt_ids=[101, 102],
        response_ids=[201, 202, 203, 204],
        loss_mask=[1, 1, 0, 1],
        n_tool_calls=1,
        code_ok=True,
        finish_reason="stop",
    )

    assert len(result.response_ids) == len(result.loss_mask)
    assert result.n_tool_calls == 1
    assert result.code_ok is True

    print("TEST 1 PASSED: valid rollout")


def test_invalid_mask():
    try:
        ToolRollout(
            text="test",
            prompt_ids=[101],
            response_ids=[201, 202],
            loss_mask=[1],
            n_tool_calls=0,
            code_ok=None,
            finish_reason="stop",
        )
    except ValueError:
        print("TEST 2 PASSED: invalid mask detected")
    else:
        raise AssertionError("Expected ValueError")


from src.rollout import extract_code, format_tool_result
def test_extract_code():
    text = (
        "Let me calculate.\n"
        "<code>print(12 * 35)</code>"
    )

    code = extract_code(text)

    assert code == "print(12 * 35)"
    print("TEST 3 PASSED: code extracted")


def test_format_tool_result():
    result = format_tool_result("420")

    assert result == "<interpreter>420</interpreter>"
    print("TEST 4 PASSED: tool result formatted")


from src.rollout import run_mock_tool_rollout


def test_mock_tool_rollout():

    # Simulated model outputs
    generated_parts = [
        "Let me calculate.\n"
        "<code>print(12 * 35)</code>\n",
        "The answer is \\boxed{420}."
    ]

    # Fake tool: does not execute any Python code
    def fake_tool_runner(code):
        assert code == "print(12 * 35)"

        return {
            "stdout": "420\n",
            "stderr": "",
            "success": True
        }

    result = run_mock_tool_rollout(
        generated_parts,
        fake_tool_runner
    )

    assert result["n_tool_calls"] == 1
    assert result["code_ok"] is True
    assert "<interpreter>420\n</interpreter>" in result["text"]
    assert "\\boxed{420}" in result["text"]

    print("TEST 5 PASSED: mock tool rollout")


from src.rollout import TokenRecorder


def test_token_recorder():

    recorder = TokenRecorder(
        prompt_ids=[101, 102]
    )

    # Model generates Python code
    recorder.add_model_tokens([11, 12, 13])

    # Tool inserts execution result
    recorder.add_tool_tokens([21, 22])

    # Model continues generating
    recorder.add_model_tokens([31, 32])

    assert recorder.response_ids == [
        11, 12, 13, 21, 22, 31, 32
    ]

    assert recorder.loss_mask == [
        1, 1, 1, 0, 0, 1, 1
    ]

    assert recorder.get_full_ids() == [
        101, 102, 11, 12, 13, 21, 22, 31, 32
    ]

    assert recorder.validate() is True

    print("TEST 6 PASSED: token recorder")

if __name__ == "__main__":
    test_valid_rollout()
    test_invalid_mask()
    test_extract_code()
    test_format_tool_result()
    test_mock_tool_rollout()
    test_token_recorder()