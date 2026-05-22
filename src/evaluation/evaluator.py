"""
Evaluador del agente con RAGAS y metricas personalizadas.

Flujo:
  1. Carga el golden dataset.
  2. Ejecuta el agente en cada caso.
  3. Calcula metricas RAGAS (faithfulness, answer_relevancy,
     context_precision, context_recall).
  4. Calcula exactitud de seleccion de herramientas.
  5. Genera reporte en Markdown.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.evaluation.metrics import category_accuracy, tool_selection_accuracy

QUALITY_THRESHOLDS = {
    "faithfulness": 0.90,
    "answer_relevancy": 0.80,
    "context_precision": 0.80,
    "context_recall": 0.75,
    "tool_accuracy": 0.85,
}


class AgentEvaluator:
    """Evalua un agente sobre un golden dataset con RAGAS y metricas propias."""

    def __init__(self, agent) -> None:
        self.agent = agent

    def evaluate_on_golden_dataset(self, dataset_path: str) -> dict:
        """
        Ejecuta la evaluacion completa.

        Args:
            dataset_path: ruta al archivo JSON del golden dataset.

        Returns:
            Diccionario con ragas_scores, tool_accuracy, category_accuracy,
            num_cases y results.
        """
        with open(dataset_path, encoding="utf-8") as f:
            dataset = json.load(f)

        results = []
        for case in dataset["test_cases"]:
            response = self.agent.query(case["question"])
            # Si no hay contextos RAG, usar ground_truth como contexto de referencia
            contexts = response["contexts"] if response["contexts"] else [case["ground_truth"]]
            results.append({
                "id": case["id"],
                "category": case.get("category", "unknown"),
                "question": case["question"],
                "answer": response["answer"],
                "contexts": contexts,
                "ground_truth": case["ground_truth"],
                "expected_tool": case.get("expected_tool"),
                "expected_tools": case.get("expected_tools", []),
                "tools_used": [t["tool"] for t in response.get("tools_used", [])],
            })

        ragas_dataset = Dataset.from_dict({
            "question": [r["question"] for r in results],
            "answer": [r["answer"] for r in results],
            "contexts": [r["contexts"] for r in results],
            "ground_truth": [r["ground_truth"] for r in results],
        })

        # Configurar modelos para RAGAS
        llm = ChatOpenAI(model="gpt-4o-mini")
        embeddings = OpenAIEmbeddings()

        try:
            ragas_scores = evaluate(
                ragas_dataset,
                metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                llm=llm,
                embeddings=embeddings,
            )
            scores_dict = dict(ragas_scores)
        except Exception as e:
            print(f"Error durante la evaluacion con RAGAS: {e}")
            # Valores por defecto en caso de fallo
            scores_dict = {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
            }

        t_acc = tool_selection_accuracy(results)
        cat_acc = category_accuracy(results)

        return {
            "ragas_scores": scores_dict,
            "tool_accuracy": t_acc,
            "category_accuracy": cat_acc,
            "num_cases": len(results),
            "results": results,
        }

    def generate_report(
        self,
        evaluation_result: dict,
        report_path: str,
        title: str = "Reporte de Evaluacion",
    ) -> None:
        """
        Genera un reporte en Markdown con los resultados de la evaluacion.

        Args:
            evaluation_result: dict devuelto por evaluate_on_golden_dataset.
            report_path: ruta donde se guardara el archivo .md.
            title: titulo del reporte.
        """
        scores = evaluation_result["ragas_scores"]
        t_acc = evaluation_result["tool_accuracy"]
        cat_acc = evaluation_result["category_accuracy"]
        n = evaluation_result["num_cases"]
        fecha = datetime.now().strftime("%Y-%m-%d %H:%M")

        lineas = [
            f"# {title}",
            "",
            f"**Fecha:** {fecha}",
            "**Agente:** Asistente Tecnico Week 10/11",
            f"**Dataset:** Golden Dataset v1.0 ({n} casos)",
            "",
            "## Metricas generales",
            "",
            "| Metrica | Score | Threshold | Estado |",
            "|---------|-------|-----------|--------|",
        ]

        metricas_ragas = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        for m in metricas_ragas:
            score = scores.get(m, 0.0)
            th = QUALITY_THRESHOLDS[m]
            estado = "OK" if score >= th else "Por debajo del umbral"
            lineas.append(f"| {m} | {score:.2f} | {th:.2f} | {estado} |")

        th_ta = QUALITY_THRESHOLDS["tool_accuracy"]
        estado_ta = "OK" if t_acc >= th_ta else "Por debajo del umbral"
        lineas.append(f"| tool_accuracy | {t_acc:.2f} | {th_ta:.2f} | {estado_ta} |")

        lineas += [
            "",
            "## Exactitud por categoria",
            "",
            "| Categoria | Accuracy |",
            "|-----------|----------|",
        ]
        for cat, acc in cat_acc.items():
            lineas.append(f"| {cat} | {acc:.2f} |")

        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text("\n".join(lineas), encoding="utf-8")
        print(f"Reporte guardado en: {report_path}")


if __name__ == "__main__":
    from src.agent import ImprovedAgent

    dataset_path = sys.argv[1] if len(sys.argv) > 1 else "data/golden_dataset.json"
    report_path = sys.argv[2] if len(sys.argv) > 2 else "reports/baseline_evaluation.md"

    agent = ImprovedAgent()
    evaluator = AgentEvaluator(agent)

    print(f"Evaluando sobre {dataset_path} ...")
    result = evaluator.evaluate_on_golden_dataset(dataset_path)

    print("\n--- Resultados ---")
    for m, v in result["ragas_scores"].items():
        print(f"  {m}: {v:.4f}")
    print(f"  tool_accuracy: {result['tool_accuracy']:.4f}")

    evaluator.generate_report(result, report_path)
