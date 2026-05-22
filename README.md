# week_11_project

## Evaluar y mejorar tu agente

Este repositorio contiene un proyecto académico del bootcamp **AI Engineering** que muestra cómo evaluar sistemáticamente un agente conversacional, identificar sus failure modes y aplicar mejoras medibles.

### Estructura del proyecto
```
week_11_project/
├─ data/
│   └─ golden_dataset.json      # Conjunto de pruebas (≥30 casos)
├─ src/
│   ├─ __init__.py
│   ├─ agent.py                 # Agente mejorado (wrapper del agente de Week 10)
│   ├─ tools.py                 # Implementación de los tools
│   ├─ evaluation/
│   │   ├─ __init__.py
│   │   ├─ evaluator.py         # Evaluación con RAGAS + LLM‑as‑a‑judge
│   │   └─ metrics.py          # Métricas personalizadas (opcional)
│   └─ improvements/
│       ├─ __init__.py
│       ├─ better_prompts.py    # Prompt con reglas estrictas
│       ├─ reranking.py         # Re‑ranking de documentos
│       └─ query_enhancement.py # Mejora de generación de consultas
├─ tests/
│   ├─ __init__.py
│   ├─ unit/
│   │   ├─ test_tools.py
│   │   └─ test_evaluation.py
│   ├─ integration/
│   │   └─ test_agent.py
│   └─ regression/
│       └─ test_golden_dataset.py
├─ notebooks/
│   └─ analysis.ipynb          # Visualizaciones de métricas
├─ requirements.txt
├─ README.md
└─ reports/
    ├─ baseline_evaluation.md
    ├─ improvement_plan.md
    └─ final_evaluation.md
```

### Instalación
```bash
# Crear entorno virtual
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate   # Windows

# Instalar dependencias
pip install -r requirements.txt
```

### Uso rápido

Para ejecutar las evaluaciones y generar los reportes:

```bash
# Evaluacion Baseline (Semana 10)
python scripts/evaluate.py baseline

# Evaluacion Final (Semana 11 - Mejorado)
python scripts/evaluate.py improved
```

Para interactuar con el agente mejorado:

```python
from src.agent import ImprovedAgent
agent = ImprovedAgent()
response = agent.query("¿Qué es FastAPI y qué tiempo hace en Madrid?")
print(response["answer"])
```

### Tests

El proyecto incluye una suite completa de pruebas:

```bash
# Ejecutar todos los tests (unitarios, integracion, regresion)
pytest
```

### Licencia
Este código es solo para fines educativos del bootcamp y no está destinado a producción.
