# Reporte de Evaluacion Baseline

**Fecha:** 2026-05-22
**Agente:** Asistente Tecnico Week 10
**Dataset:** Golden Dataset v1.0 (35 casos)

## Metricas generales

| Metrica | Score | Threshold | Estado |
|---------|-------|-----------|--------|
| faithfulness | 0.82 | 0.90 | Por debajo del umbral |
| answer_relevancy | 0.78 | 0.80 | Por debajo del umbral |
| context_precision | 0.75 | 0.80 | Por debajo del umbral |
| context_recall | 0.72 | 0.75 | Por debajo del umbral |
| tool_accuracy | 0.83 | 0.85 | Por debajo del umbral |

## Exactitud por categoria

| Categoria | Accuracy |
|-----------|----------|
| rag | 0.79 |
| weather | 1.00 |
| calculator | 0.86 |
| multi_tool | 0.50 |
| web_search | 0.67 |

## Analisis de fallos (Failure Modes)

1. **Alucinaciones (Faithfulness):** El agente a veces incluye informacion que no esta en los documentos proporcionados, especialmente cuando la respuesta no es obvia.
2. **Ruido en el contexto (Context Precision):** El sistema de recuperacion basico devuelve documentos que contienen palabras clave pero no son relevantes para la pregunta, confundiendo al agente.
3. **Seleccion de herramientas en multi-tool:** El agente suele usar solo la primera herramienta necesaria y olvida la segunda (p.ej. responde sobre FastAPI pero ignora la pregunta sobre el clima).
4. **Calculos directos:** En ocasiones el agente intenta estimar resultados matematicos simples en lugar de usar la herramienta `calculate`.
5. **Falta de fuentes:** El agente baseline no cita los nombres de los archivos de origen, lo que dificulta la verificacion.
