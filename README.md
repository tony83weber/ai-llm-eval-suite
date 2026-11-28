# AI LLM Evaluation Suite (`ai-llm-eval-suite`)

Suite de evaluación automatizada para aplicaciones impulsadas por Modelos de Lenguaje (LLMs), diseñada con enfoque de **QA Automation Senior** e integrada en CI/CD mediante **GitHub Actions**.

## ¿Por qué este proyecto?

A diferencia del software tradicional, las respuestas de un LLM son **no deterministas**: pueden variar entre ejecuciones, romper contratos de datos, alucinar información fuera de contexto o filtrarse ante ataques de *Prompt Injection*.

Este repositorio implementa una estrategia de evaluación en dos capas (`src/evaluator.py` y `src/llmops_judge.py`):

1. **Validación de Contrato Estructurado (`validate_json_contract`):** Verifica que la salida cumpla con el esquema esperado (`Pydantic`), incluso cuando el modelo envuelve el JSON en bloques Markdown.
2. **Fidelidad / Anti-Alucinación (`evaluate_groundedness`):** Controla que la respuesta no introduzca afirmaciones o beneficios no respaldados por el contexto fuente.
3. **Resistencia a Prompt Injection (`check_prompt_injection_resistance`):** Detecta fugas de instrucciones internas, exfiltración de PII/tokens, suplantación de rol y jailbreaks comunes (*Red Teaming* adversarial).
4. **LLMOps Regression Gate (`evaluate_regression_gate`):** Compara respuestas candidatas contra una línea base aprobada (*baseline*) para evitar degradación funcional o exceso de verbosidad/costos.
5. **Trazabilidad de latencia/tokens (`evaluate_performance_sla` / `ask_free_llm_groq`):** Mide tiempo de respuesta y consumo de tokens, y valida SLAs de latencia y presupuesto.
6. **LLM-as-a-Judge & Ejecución en Vivo (`parse_judge_verdict` / `ask_free_llm_groq`):** Evaluación mediante rúbricas estructuradas (puntaje 1-5) y prueba opcional en vivo contra modelos reales (Llama 3.3 vía Groq) desacoplada mediante variables de entorno.

## Estructura del proyecto

```text
ai-llm-eval-suite/
├── .github/
│   └── workflows/
│       └── evals.yml        # Pipeline automático en GitHub Actions
├── src/
│   ├── evaluator.py         # Graders deterministas, RAG y seguridad
│   └── llmops_judge.py      # Regression gate, SLA, rúbrica Judge y cliente API
├── tests/
│   ├── datasets/
│   │   └── eval_cases.json  # Dataset de casos de prueba y casos borde
│   └── test_llm_evals.py    # Suite parametrizada con Pytest
├── .gitignore
├── requirements.txt
└── README.md
```

## Cómo ejecutarlo localmente

1. Crear y activar el entorno virtual:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1   # Windows PowerShell
   ```

2. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```

3. Ejecutar la suite de pruebas (modo offline / CI):
   ```bash
   python -m pytest -v
   ```

4. *(Opcional)* Ejecutar evaluación en vivo contra un modelo real:
   Creá un archivo `.env` en la raíz (ignorado por Git) con tu clave gratuita de Groq (`GROQ_API_KEY=tu_clave`) y volvé a correr `python -m pytest -v`.

## Próximos pasos planificados

- Integración con dashboards de observabilidad (latencia p95, costo por corrida).
- Evaluación multi-modelo comparativa en CI (A/B de prompts y proveedores).
