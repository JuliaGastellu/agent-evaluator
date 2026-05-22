import pytest
import json
from unittest.mock import MagicMock, patch
from src.agent import ImprovedAgent
from src.evaluation.evaluator import AgentEvaluator

@pytest.fixture
def golden_dataset_path():
    return "data/golden_dataset.json"

@patch("src.agent.ChatOpenAI")
@patch("src.agent.AgentExecutor")
@patch("src.tools.get_reranked_retriever")
def test_quality_gate_mock(mock_rerank, mock_executor, mock_llm, golden_dataset_path):
    """
    Simula una evaluacion sobre el golden dataset para verificar que
    el flujo de evaluacion funciona correctamente.
    """
    # Mock de la respuesta del agente para cualquier pregunta
    mock_executor.return_value.invoke.return_value = {
        "output": "Respuesta simulada",
        "intermediate_steps": []
    }
    
    agent = ImprovedAgent()
    evaluator = AgentEvaluator(agent)
    
    # Solo probamos con los primeros 3 casos para rapidez
    with open(golden_dataset_path, "r", encoding="utf-8") as f:
        full_data = json.load(f)
        small_dataset = {"test_cases": full_data["test_cases"][:3]}
    
    with patch("json.load", return_value=small_dataset):
        # Mock de RAGAS evaluate para evitar llamadas a LLM
        with patch("src.evaluation.evaluator.evaluate") as mock_ragas:
            mock_ragas.return_value = {
                "faithfulness": 0.95,
                "answer_relevancy": 0.90,
                "context_precision": 0.90,
                "context_recall": 0.85
            }
            
            result = evaluator.evaluate_on_golden_dataset(golden_dataset_path)
            
            assert result["num_cases"] == 3
            assert result["ragas_scores"]["faithfulness"] >= 0.90
            assert "tool_accuracy" in result
            print("\n✅ Flujo de evaluacion verificado con mocks")
