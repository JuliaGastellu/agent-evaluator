import pytest
from unittest.mock import patch, MagicMock
from src.tools import search_documents, get_weather, calculate, search_web

def test_calculate_basic():
    assert calculate.invoke("2 + 2") == "4"
    assert calculate.invoke("10 * 5") == "50"
    assert calculate.invoke("2 ** 3") == "8"

def test_calculate_advanced():
    assert calculate.invoke("sqrt(144)") == "12"
    assert float(calculate.invoke("pi")) > 3.14

def test_search_web_simulated():
    assert "USD 67,000" in search_web.invoke("bitcoin")
    assert "avances en modelos multimodales" in search_web.invoke("inteligencia artificial")
    assert "Resultado simulado" in search_web.invoke("algo desconocido")

@patch("src.tools.get_reranked_retriever")
@patch("src.tools.get_vectorstore")
def test_search_documents_mock(mock_vs, mock_rerank):
    mock_doc = MagicMock()
    mock_doc.page_content = "FastAPI es genial"
    mock_doc.metadata = {"source": "test.md"}
    
    mock_rerank.return_value.invoke.return_value = [mock_doc]
    
    result = search_documents.invoke("que es fastapi")
    assert "FastAPI es genial" in result
    assert "test.md" in result

@patch("requests.get")
def test_get_weather_mock(mock_get):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "main": {"temp": 25, "humidity": 50},
        "weather": [{"description": "cielo despejado"}]
    }
    mock_response.raise_for_status.return_value = None
    mock_get.return_value = mock_response
    
    with patch.dict("os.environ", {"OPENWEATHER_API_KEY": "fake_key"}):
        result = get_weather.invoke("Madrid")
        assert "25 grados" in result
        assert "cielo despejado" in result
