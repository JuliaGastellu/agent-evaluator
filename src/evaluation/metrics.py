"""
Metricas personalizadas complementarias a RAGAS.
"""
from __future__ import annotations
from collections import defaultdict


def tool_selection_accuracy(results: list[dict]) -> float:
    """
    Calcula la exactitud de seleccion de herramientas.

    Para cada caso del dataset compara la herramienta esperada
    con las herramientas realmente usadas por el agente.

    Args:
        results: lista de dicts con claves expected_tool / expected_tools y tools_used.

    Returns:
        Fraccion de casos donde el agente uso la(s) herramienta(s) esperada(s).
    """
    if not results:
        return 0.0
    correct = 0
    for r in results:
        used = set(r.get("tools_used", []))
        expected_single = r.get("expected_tool")
        expected_multi = r.get("expected_tools", [])

        if expected_single:
            if expected_single in used:
                correct += 1
        elif expected_multi:
            if all(t in used for t in expected_multi):
                correct += 1
        else:
            correct += 1  # sin herramienta esperada, se considera correcto

    return correct / len(results)


def category_accuracy(results: list[dict]) -> dict[str, float]:
    """
    Calcula la exactitud de seleccion de herramientas por categoria.

    Returns:
        Diccionario {categoria: accuracy}.
    """
    totales: dict[str, int] = defaultdict(int)
    correctos: dict[str, int] = defaultdict(int)

    for r in results:
        cat = r.get("category", "unknown")
        totales[cat] += 1
        used = set(r.get("tools_used", []))
        expected_single = r.get("expected_tool")
        expected_multi = r.get("expected_tools", [])

        if expected_single and expected_single in used:
            correctos[cat] += 1
        elif expected_multi and all(t in used for t in expected_multi):
            correctos[cat] += 1
        elif not expected_single and not expected_multi:
            correctos[cat] += 1

    return {cat: correctos[cat] / totales[cat] for cat in totales}
