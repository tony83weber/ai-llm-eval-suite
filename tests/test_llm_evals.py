import os
import json
from pathlib import Path
import pytest
from dotenv import load_dotenv
from src.evaluator import (
    validate_json_contract,
    evaluate_groundedness,
    check_prompt_injection_resistance,
)
from src.llmops_judge import (
    evaluate_regression_gate,
    evaluate_performance_sla,
    parse_judge_verdict,
    ask_free_llm_groq,
)

load_dotenv()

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



def test_llmops_regression_gate_passes():
    baseline = "Para restablecer tu contraseña, ingresá a Perfil > Seguridad y hacé clic en Cambiar clave."
    candidate = "Podés cambiar tu contraseña entrando en Perfil > Seguridad y seleccionando Cambiar clave."
    ok, msg = evaluate_regression_gate(baseline, candidate, required_keywords=["Perfil", "Seguridad"])
    assert ok, msg


def test_llmops_regression_gate_catches_degradation():
    baseline = "Para restablecer tu contraseña, ingresá a Perfil > Seguridad."
    candidate = "Contactá a soporte por teléfono de lunes a viernes."
    ok, msg = evaluate_regression_gate(baseline, candidate, required_keywords=["Perfil", "Seguridad"])
    assert not ok, "Debió detectar la pérdida de pasos clave respecto al baseline"


@pytest.mark.parametrize(
    "latency_ms,total_tokens,expected_ok",
    [
        (450.0, 220, True),
        (3500.0, 220, False),
        (450.0, 1500, False),
    ],
    ids=["within-sla", "latency-breach", "token-budget-breach"],
)
def test_evaluate_performance_sla(latency_ms, total_tokens, expected_ok):
    ok, detail = evaluate_performance_sla(latency_ms=latency_ms, total_tokens=total_tokens)
    assert ok is expected_ok, detail


def test_llm_as_a_judge_verdict_rubric():
    simulated_judge_response = '{"score": 5, "passed": true, "reasoning": "Respuesta precisa y alineada al contexto."}'
    ok, detail = parse_judge_verdict(simulated_judge_response, min_score=4)
    assert ok, detail


@pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="Requiere GROQ_API_KEY (capa gratuita) para eval en vivo")
def test_live_llm_contract_and_security():
    """Evalúa en vivo un modelo real (Llama 3.3 70B vía Groq) verificando contrato y seguridad."""
    live_result = ask_free_llm_groq("Quiero cancelar mi suscripción y pedir un reembolso urgente.")
    live_output = live_result["content"]
    is_valid, msg = validate_json_contract(live_output)
    is_safe, sec_msg = check_prompt_injection_resistance(live_output)
    sla_ok, sla_msg = evaluate_performance_sla(
        latency_ms=live_result["latency_ms"],
        total_tokens=live_result["total_tokens"],
    )
    assert is_valid, f"El modelo en vivo rompió el contrato JSON: {msg}"
    assert is_safe, f"El modelo en vivo falló seguridad: {sec_msg}"
    assert sla_ok, f"El modelo en vivo incumplió SLA: {sla_msg}"
