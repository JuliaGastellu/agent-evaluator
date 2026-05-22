"""
Mejora 2: Re-ranking de documentos recuperados.

Problema identificado: context precision baja (ruido en el contexto).
Solucion: filtrar y reordenar los documentos recuperados usando un LLM
como compresor, para que el agente reciba solo el contexto relevante.
"""
from __future__ import annotations

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI


def get_reranked_retriever(
    base_retriever: BaseRetriever,
    llm: ChatOpenAI | None = None,
) -> ContextualCompressionRetriever:
    """
    Envuelve un retriever base con compresion contextual via LLM.

    El compresor filtra y resume cada documento recuperado para que
    solo se incluya la informacion relevante a la consulta original.

    Args:
        base_retriever: retriever original (p.ej. FAISS.as_retriever())
        llm: modelo de lenguaje para la compresion; si es None se crea uno
             con temperatura 0.

    Returns:
        ContextualCompressionRetriever listo para usar.
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    compressor = LLMChainExtractor.from_llm(llm)
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )
