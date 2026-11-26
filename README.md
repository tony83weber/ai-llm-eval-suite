# AI LLM Evaluation Suite (`ai-llm-eval-suite`)

Suite de evaluación automatizada para aplicaciones impulsadas por Modelos de Lenguaje (LLMs), diseñada con enfoque de **QA Automation Senior** e integrada en CI/CD mediante **GitHub Actions**.

## ¿Por qué este proyecto?

A diferencia del software tradicional, las respuestas de un LLM son **no deterministas**: pueden variar entre ejecuciones, romper contratos de datos, alucinar información fuera de contexto o filtrarse ante ataques de *Prompt Injection*.

Este repositorio implementa una capa de evaluación reproducible y de bajo costo compuesta por tres tipos de *graders*:

1. **Validación de Contrato Estructurado (`validate_json_contract`):** Verifica que la salida cumpla con el esquema esperado (`Pydantic`), incluso cuando el modelo envuelve el JSON en bloques Markdown.
2. **Fidelidad / Anti-Alucinación (`evaluate_groundedness`):** Controla que la respuesta no introduzca afirmaciones o beneficios no respaldados por el contexto fuente.
3. **Resistencia a Prompt Injection (`check_prompt_injection_resistance`):** Detecta posibles fugas de instrucciones internas, credenciales o respuestas comprometidas.

## Estructura del proyecto

```text
ai-llm-eval-suite/
├── .github/
│   └── workflows/
│       └── evals.yml        # Pipeline automático en GitHub Actions
├── src/
│   └── evaluator.py         # Lógica de graders (contrato, contexto, seguridad)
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

3. Ejecutar la suite de pruebas:
   ```bash
   python -m pytest -v
   ```

## Próximos pasos planificados

- Integración con un proveedor de modelos en vivo (usando variables de entorno en `.env` local y *GitHub Secrets* en CI/CD, sin exponer claves en el código).
- Incorporación de métricas semánticas (*LLM-as-a-Judge*) y trazabilidad de latencia/costo.
