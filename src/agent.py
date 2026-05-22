"""
Agente mejorado Week 11.

Integra las tres mejoras identificadas durante la evaluacion baseline:
  1. Prompt engineering para groundedness (better_prompts.py)
  2. Re-ranking de documentos (reranking.py)
  3. Tool descriptions mejoradas con ejemplos (tools.py)
"""
from __future__ import annotations

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_openai_functions_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from src.tools import ALL_TOOLS
from src.improvements.better_prompts import SYSTEM_PROMPT
from src.improvements.query_enhancement import build_enhanced_instruction

load_dotenv()


class ImprovedAgent:
    """
    Agente conversacional mejorado con prompt estricto, re-ranking
    y descripciones de herramientas enriquecidas.
    """

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0) -> None:
        self.llm = ChatOpenAI(model=model, temperature=temperature)

        # Prompt con reglas estrictas (Mejora 1)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        self.tools = ALL_TOOLS

        agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt,
        )
        self.executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=False,
            max_iterations=6,
            return_intermediate_steps=True,
        )

    def query(self, question: str) -> dict:
        """
        Ejecuta el agente con la pregunta dada.

        Args:
            question: pregunta en lenguaje natural.

        Returns:
            Diccionario con:
              - answer: respuesta final del agente
              - tools_used: lista de dicts {tool, input, output}
              - contexts: lista de strings usados como contexto RAG
        """
        # Instruccion adicional para consultas multi-herramienta (Mejora adicional)
        enhanced = build_enhanced_instruction(question)
        full_input = f"{enhanced}\n\n{question}" if enhanced else question

        result = self.executor.invoke({"input": full_input})

        tools_used = []
        contexts = []
        for action, observation in result.get("intermediate_steps", []):
            tools_used.append({
                "tool": action.tool,
                "input": action.tool_input,
                "output": str(observation),
            })
            if action.tool == "search_documents":
                contexts.append(str(observation))

        return {
            "answer": result["output"],
            "tools_used": tools_used,
            "contexts": contexts,
        }
