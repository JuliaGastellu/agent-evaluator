# Plan de Mejoras - Semana 11

Basado en la evaluacion baseline, se han identificado tres areas criticas de mejora:

## Mejora 1: Prompt Engineering para Groundedness

**Problema:** Faithfulness baja (0.82) y falta de citas.
**Causa:** El agente confia demasiado en su conocimiento interno e ignora las limitaciones de los documentos.
**Solucion:** 
- Implementar un `SYSTEM_PROMPT` con reglas estrictas.
- Instruccion explícita: "SOLO usa informacion de las herramientas".
- Obligatoriedad de citar fuentes.
- Frase de seguridad: "No tengo esa informacion en los documentos disponibles".

## Mejora 2: Re-ranking de Documentos con LLM

**Problema:** Context Precision (0.75) y Context Recall (0.72) bajos.
**Causa:** El retrieval semantico simple (Top-K) trae documentos ruidosos o irrelevantes.
**Solucion:**
- Utilizar `ContextualCompressionRetriever` con `LLMChainExtractor`.
- El LLM filtrara y resumira los documentos recuperados por FAISS antes de pasarlos al agente.
- Aumentar el K inicial de busqueda para asegurar que la informacion relevante este presente antes del re-ranking.

## Mejora 3: Optimizacion de Tool Selection y Multi-tool handling

**Problema:** Tool Accuracy (0.83) y fallos en consultas complejas (multi_tool 0.50).
**Causa:** Descripciones de herramientas ambiguas y falta de guia en consultas con multiples intenciones.
**Solucion:**
- Enriquecer las descripciones de las herramientas con ejemplos claros de uso.
- Implementar un pre-procesador de consultas (`query_enhancement.py`) que detecte si se requieren multiples herramientas y añada una instruccion de refuerzo al prompt del usuario.
- Instrucciones explicitas en el prompt para usar `calculate` siempre en operaciones matematicas.
