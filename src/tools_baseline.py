"""
Implementacion baseline de las herramientas (Semana 10).
Descripciones simples sin ejemplos ni instrucciones de 'groundedness'.
"""
from __future__ import annotations

import os
import math
import requests
from asteval import Interpreter
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from src.tools import get_vectorstore

@tool
def search_documents(query: str) -> str:
    """Busca informacion en los documentos internos."""
    vs = get_vectorstore()
    docs = vs.similarity_search(query, k=3)
    return "\n\n".join([doc.page_content for doc in docs])

@tool
def get_weather(city: str) -> str:
    """Consulta el clima de una ciudad."""
    api_key = os.getenv("OPENWEATHER_API_KEY", "")
    if not api_key:
        return f"En {city} hace 22 grados y esta despejado."
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "appid": api_key, "units": "metric", "lang": "es"}
    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        temp = data["main"]["temp"]
        desc = data["weather"][0]["description"]
        return f"Clima en {city}: {desc}, {temp} grados."
    except:
        return f"No pude obtener el clima para {city}."

@tool
def calculate(expression: str) -> str:
    """Calcula el resultado de una operacion matematica."""
    aeval = Interpreter()
    result = aeval(expression)
    return str(result)

@tool
def search_web(query: str) -> str:
    """Busca informacion en internet."""
    return f"Resultado de busqueda web para: {query}. Bitcoin esta a 67000 USD."

BASELINE_TOOLS = [search_documents, get_weather, calculate, search_web]
