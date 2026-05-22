import sys
import os
from pathlib import Path

# Agregar el directorio raiz al path
sys.path.append(str(Path(__file__).parent.parent))

from src.evaluation.evaluator import AgentEvaluator
from src.agent_baseline import BaselineAgent
from src.agent import ImprovedAgent

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    
    if mode == "baseline":
        print("--- Evaluando Agente Baseline ---")
        agent = BaselineAgent()
        report_path = "reports/baseline_evaluation.md"
        title = "Reporte de Evaluacion Baseline"
    else:
        print("--- Evaluando Agente Mejorado ---")
        agent = ImprovedAgent()
        report_path = "reports/final_evaluation.md"
        title = "Reporte de Evaluacion Final"
    
    dataset_path = "data/golden_dataset.json"
    evaluator = AgentEvaluator(agent)
    
    print(f"Evaluando sobre {dataset_path} ...")
    result = evaluator.evaluate_on_golden_dataset(dataset_path)
    
    print("\n--- Resultados ---")
    for m, v in result["ragas_scores"].items():
        print(f"  {m}: {v:.4f}")
    print(f"  tool_accuracy: {result['tool_accuracy']:.4f}")
    
    evaluator.generate_report(result, report_path, title=title)
    print(f"Evaluacion completada. Reporte en {report_path}")

if __name__ == "__main__":
    main()
