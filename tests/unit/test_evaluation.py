import pytest
from src.evaluation.metrics import tool_selection_accuracy, category_accuracy

def test_tool_selection_accuracy():
    results = [
        {"tools_used": ["search_documents"], "expected_tool": "search_documents"},
        {"tools_used": ["get_weather"], "expected_tool": "get_weather"},
        {"tools_used": ["calculate"], "expected_tool": "get_weather"}, # Error
        {"tools_used": ["search_documents", "calculate"], "expected_tools": ["search_documents", "calculate"]},
        {"tools_used": ["search_documents"], "expected_tools": ["search_documents", "calculate"]}, # Error
    ]
    # 3 correctos de 5 = 0.6
    assert tool_selection_accuracy(results) == 0.6

def test_category_accuracy():
    results = [
        {"category": "rag", "tools_used": ["search_documents"], "expected_tool": "search_documents"},
        {"category": "rag", "tools_used": ["calculate"], "expected_tool": "search_documents"},
        {"category": "weather", "tools_used": ["get_weather"], "expected_tool": "get_weather"},
    ]
    accs = category_accuracy(results)
    assert accs["rag"] == 0.5
    assert accs["weather"] == 1.0
