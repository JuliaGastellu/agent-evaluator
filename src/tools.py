"""
Implementacion de los cuatro tools del agente:
  - search_documents: busqueda en vectorstore en memoria
  - get_weather: consulta a OpenWeatherMap
  - calculate: evaluacion de expresiones matematicas con asteval
  - search_web: busqueda web simplificada
"""
from __future__ import annotations

import os
import math
import requests
from asteval import Interpreter
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Vectorstore en memoria con documentos de ejemplo
# ---------------------------------------------------------------------------

_DOCS = [
    Document(
        page_content=(
            "FastAPI es un framework web moderno y de alto rendimiento para Python, "
            "basado en los tipos de datos de Python 3.7+ y construido sobre Starlette y Pydantic. "
            "Fue creado por Sebastian Ramirez y publicado en 2018."
        ),
        metadata={"source": "fastapi_intro.md"},
    ),
    Document(
        page_content=(
            "LangChain es un framework de codigo abierto para construir aplicaciones "
            "potenciadas por modelos de lenguaje. Permite encadenar componentes como "
            "modelos, prompts, memorias y herramientas."
        ),
        metadata={"source": "langchain_intro.md"},
    ),
    Document(
        page_content=(
            "RAG (Retrieval-Augmented Generation) combina recuperacion de documentos "
            "con generacion de texto. El modelo recibe fragmentos relevantes como contexto "
            "antes de generar la respuesta."
        ),
        metadata={"source": "rag_overview.md"},
    ),
    Document(
        page_content=(
            "Docker es una plataforma para empaquetar, distribuir y ejecutar aplicaciones "
            "en contenedores. Un contenedor incluye todo lo necesario para ejecutar una "
            "aplicacion: codigo, runtime, librerias y configuracion."
        ),
        metadata={"source": "docker_basics.md"},
    ),
    Document(
        page_content=(
            "Los transformers son arquitecturas de redes neuronales basadas en el mecanismo "
            "de atencion. Fueron introducidos en el paper 'Attention is All You Need' en 2017 "
            "por investigadores de Google."
        ),
        metadata={"source": "transformers_intro.md"},
    ),
    Document(
        page_content=(
            "Pytest es el framework de testing mas popular en Python. Permite escribir tests "
            "simples con funciones y fixtures, y soporta plugins para cobertura, mock y mas."
        ),
        metadata={"source": "pytest_guide.md"},
    ),
    Document(
        page_content=(
            "Pydantic es una libreria Python para validacion de datos usando anotaciones de tipo. "
            "Permite definir modelos de datos con validacion automatica y serializacion a JSON."
        ),
        metadata={"source": "pydantic_intro.md"},
    ),
    Document(
        page_content=(
            "FAISS (Facebook AI Similarity Search) es una libreria para busqueda eficiente "
            "de vectores similares. Se usa frecuentemente como vectorstore en aplicaciones RAG."
        ),
        metadata={"source": "faiss_intro.md"},
    ),
]

_vectorstore: FAISS | None = None


def get_vectorstore() -> FAISS:
    """Devuelve el vectorstore en memoria, creandolo si no existe."""
    global _vectorstore
    if _vectorstore is None:
        embeddings = OpenAIEmbeddings()
        _vectorstore = FAISS.from_documents(_DOCS, embeddings)
    return _vectorstore


# ---------------------------------------------------------------------------
# Tools
from src.improvements.reranking import get_reranked_retriever

# ---------------------------------------------------------------------------

@tool
def search_documents(query: str) -> str:
    """
    Busca informacion tecnica en la base de documentos interna.

    USA esta tool cuando el usuario pregunte sobre:
    - Frameworks o librerias (FastAPI, LangChain, Pydantic, FAISS, Docker, Pytest)
    - Conceptos tecnicos como RAG, transformers, embeddings
    - Cualquier pregunta sobre tecnologia que pueda estar en la documentacion interna

    NO uses esta tool para preguntas sobre clima, calculos matematicos o noticias actuales.

    Ejemplos:
    - 'Que es FastAPI?' -> search_documents('FastAPI')
    - 'Como funciona RAG?' -> search_documents('RAG retrieval augmented generation')
    - 'Que es Pydantic?' -> search_documents('Pydantic validacion datos')
    """
    vs = get_vectorstore()
    base_retriever = vs.as_retriever(search_kwargs={"k": 5})
    reranked_retriever = get_reranked_retriever(base_retriever)
    
    docs = reranked_retriever.invoke(query)
    if not docs:
        return "No se encontro informacion relevante en los documentos."
    partes = []
    for i, doc in enumerate(docs, 1):
        fuente = doc.metadata.get("source", "desconocido")
        partes.append(f"[Fuente {i}: {fuente}]\n{doc.page_content}")
    return "\n\n".join(partes)


@tool
def get_weather(city: str) -> str:
    """
    Consulta el clima actual de una ciudad usando la API de OpenWeatherMap.

    USA esta tool SIEMPRE que el usuario pregunte sobre:
    - Clima, temperatura, lluvia, viento en cualquier ciudad
    - Condiciones meteorologicas actuales

    Ejemplos:
    - 'Cual es el clima en Madrid?' -> get_weather('Madrid')
    - 'Que temperatura hace en Buenos Aires?' -> get_weather('Buenos Aires')
    - 'Va a llover en Londres?' -> get_weather('London')
    """
    api_key = os.getenv("OPENWEATHER_API_KEY", "")
    if not api_key:
        return (
            f"Simulacion (sin clave de API): En {city} la temperatura es de 22 grados, "
            "cielo despejado y humedad del 60%."
        )
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "appid": api_key, "units": "metric", "lang": "es"}
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        temp = data["main"]["temp"]
        desc = data["weather"][0]["description"]
        humedad = data["main"]["humidity"]
        return (
            f"Clima en {city}: {desc}, temperatura {temp} grados Celsius, "
            f"humedad {humedad}%."
        )
    except requests.RequestException as exc:
        return f"Error al consultar el clima: {exc}"


@tool
def calculate(expression: str) -> str:
    """
    Calcula expresiones matematicas con precision.

    USA esta tool SIEMPRE para:
    - Porcentajes: '15% de 1234' -> calculate('1234 * 0.15')
    - Multiplicaciones y divisiones
    - Potencias: '2 elevado a 10' -> calculate('2 ** 10')
    - Raices: 'raiz de 144' -> calculate('sqrt(144)')
    - Cualquier operacion aritmetica

    NUNCA estimes un resultado matematico. Siempre usa esta tool.

    Ejemplos:
    - '15% de 1234.56' -> calculate('1234.56 * 0.15')
    - '2 elevado a 10' -> calculate('2 ** 10')
    - 'raiz de 144' -> calculate('sqrt(144)')
    """
    aeval = Interpreter()
    aeval.symtable.update({
        "sqrt": math.sqrt,
        "pi": math.pi,
        "sin": math.sin,
        "cos": math.cos,
        "log": math.log,
        "log10": math.log10,
        "abs": abs,
    })
    result = aeval(expression)
    if aeval.error:
        errores = "; ".join(str(e.get_error()) for e in aeval.error)
        return f"Error en la expresion: {errores}"
    if isinstance(result, float) and result == int(result):
        return str(int(result))
    return str(result)


@tool
def search_web(query: str) -> str:
    """
    Busca informacion actualizada en internet.

    USA esta tool cuando el usuario pregunte sobre:
    - Precios actuales (acciones, criptomonedas, commodities)
    - Noticias recientes
    - Informacion que cambia frecuentemente
    - Eventos actuales

    NO uses esta tool para informacion tecnica que ya esta en los documentos internos.

    Ejemplos:
    - 'Precio de Bitcoin hoy' -> search_web('precio Bitcoin hoy')
    - 'Ultimas noticias sobre IA' -> search_web('noticias inteligencia artificial 2024')
    """
    respuestas_simuladas = {
        "bitcoin": "Bitcoin (BTC) cotiza aproximadamente en USD 67,000 segun datos recientes del mercado.",
        "ethereum": "Ethereum (ETH) cotiza aproximadamente en USD 3,500 segun datos recientes del mercado.",
        "inteligencia artificial": "Las ultimas noticias en IA incluyen avances en modelos multimodales y agentes autonomos.",
        "default": f"Resultado simulado para '{query}': informacion actualizada no disponible sin clave de API.",
    }
    query_lower = query.lower()
    for clave, respuesta in respuestas_simuladas.items():
        if clave in query_lower:
            return respuesta
    return respuestas_simuladas["default"]


ALL_TOOLS = [search_documents, get_weather, calculate, search_web]
