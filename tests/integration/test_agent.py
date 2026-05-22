import pytest
from unittest.mock import MagicMock, patch
from src.agent import ImprovedAgent

@patch("src.agent.ChatOpenAI")
@patch("src.agent.AgentExecutor")
def test_agent_query_structure(mock_executor, mock_llm):
    # Configurar el mock para devolver una respuesta estructurada
    mock_executor.return_value.invoke.return_value = {
        "output": "La respuesta final",
        "intermediate_steps": [
            (MagicMock(tool="search_documents", tool_input="query"), "resultado doc")
        ]
    }
    
    agent = ImprovedAgent()
    response = agent.query("pregunta")
    
    assert response["answer"] == "La respuesta final"
    assert len(response["tools_used"]) == 1
    assert response["tools_used"][0]["tool"] == "search_documents"
    assert "resultado doc" in response["contexts"]
