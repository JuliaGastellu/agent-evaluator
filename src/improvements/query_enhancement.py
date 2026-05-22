"""
Mejora adicional: Deteccion de consultas multi-herramienta.

Problema identificado: el agente solo usa la primera herramienta en
preguntas que requieren varias y abandona las siguientes.
Solucion: pre-procesar la pregunta para detectar cuantas herramientas
se necesitan e incluir una instruccion explicita en el prompt.
"""
from __future__ import annotations

KEYWORDS_TOOL: dict[str, list[str]] = {
    "search_documents": [
        "que es", "como funciona", "explica", "describe", "framework",
        "libreria", "rag", "transformer", "docker", "pydantic", "faiss",
        "langchain", "fastapi", "pytest",
    ],
    "get_weather": [
        "clima", "temperatura", "lluvia", "viento", "tiempo en",
        "meteorolog", "grados", "calor", "frio",
    ],
    "calculate": [
        "%", "porcentaje", "cuanto es", "calcula", "suma", "resta",
        "multiplica", "divide", "potencia", "raiz", "elevado",
    ],
    "search_web": [
        "precio", "cotizacion", "hoy", "actualidad", "noticia",
        "bitcoin", "ethereum", "bolsa", "mercado",
    ],
}


def detect_required_tools(question: str) -> list[str]:
    """
    Detecta las herramientas necesarias para responder una pregunta.

    Args:
        question: pregunta del usuario en texto libre.

    Returns:
        Lista de nombres de herramientas necesarias, sin duplicados.
    """
    question_lower = question.lower()
    tools_needed = []
    for tool_name, keywords in KEYWORDS_TOOL.items():
        if any(kw in question_lower for kw in keywords):
            tools_needed.append(tool_name)
    return tools_needed


def build_enhanced_instruction(question: str) -> str:
    """
    Genera una instruccion adicional que indica explicitamente que herramientas
    usar cuando la pregunta requiere multiples herramientas.

    Args:
        question: pregunta original del usuario.

    Returns:
        Instruccion en texto o cadena vacia si no aplica.
    """
    tools = detect_required_tools(question)
    if len(tools) <= 1:
        return ""
    lista = ", ".join(tools)
    return (
        f"ATENCION: esta pregunta requiere usar las siguientes herramientas: {lista}. "
        "Usa TODAS antes de formular tu respuesta final."
    )
