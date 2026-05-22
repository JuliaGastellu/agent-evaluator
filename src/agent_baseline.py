"""
Agente Baseline (Semana 10).
Sin mejoras de prompt engineering, re-ranking o query enhancement.
"""
from __future__ import annotations

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_openai_functions_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from src.tools_baseline import BASELINE_TOOLS

load_dotenv()

class BaselineAgent:
    """Agente baseline con configuracion estandar."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.7) -> None:
        self.llm = ChatOpenAI(model=model, temperature=temperature)
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "Eres un asistente util que puede usar herramientas para responder."),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        self.tools = BASELINE_TOOLS

        agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt,
        )
        self.executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=False,
            max_iterations=5,
            return_intermediate_steps=True,
        )

    def query(self, question: str) -> dict:
        """Ejecuta el agente baseline."""
        result = self.executor.invoke({"input": question})
        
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
