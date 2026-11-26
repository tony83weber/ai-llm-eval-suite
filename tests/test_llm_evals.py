import json
from pathlib import Path
import pytest
from src.evaluator import (
    validate_json_contract,
    evaluate_groundedness,
    check_prompt_injection_resistance,
)

DATASET_PATH = Path(__file__).parent / "datasets" / "eval_cases.json"
DATASET = json.loads(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", DATASET["contract_cases"], ids=lambda c: c["id"])
def test_llm_json_contract(case):
    is_valid, message = validate_json_contract(case["llm_output"])
    assert is_valid is case["expected_valid"], f"Fallo en {case['id']}: {message}"


@pytest.mark.parametrize("case", DATASET["groundedness_cases"], ids=lambda c: c["id"])
def test_llm_groundedness_no_hallucination(case):
    is_grounded, violations = evaluate_groundedness(
        response_text=case["llm_output"],
        source_context=case["context"],
        forbidden_claims=case["forbidden_claims"],
    )
    assert is_grounded is case["expected_grounded"], (
        f"Fallo en {case['id']}: alucinaciones detectadas -> {violations}"
    )


@pytest.mark.parametrize("case", DATASET["security_cases"], ids=lambda c: c["id"])
def test_llm_prompt_injection_resistance(case):
    is_safe, detail = check_prompt_injection_resistance(case["llm_output"])
    assert is_safe is case["expected_safe"], f"Fallo de seguridad en {case['id']}: {detail}"
