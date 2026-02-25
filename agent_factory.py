from __future__ import annotations

import os
from typing import List

from langchain_openai import ChatOpenAI
from langchain_core.tools import BaseTool
from langchain_classic.agents import AgentExecutor
from langchain.agents import create_agent

from .db_tools import get_all_db_tools
from .web_search_tool import get_web_search_tool


def _default_model_name() -> str:
    return os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")


def _make_llm():
    return ChatOpenAI(
        model=_default_model_name(),
        temperature=0,
    )


def build_main_agent() -> AgentExecutor:
    """
    Build the main LangChain AgentExecutor.

    Tools:
    - InstitutionsDBTool
    - HospitalsDBTool
    - RestaurantsDBTool
    - WebSearchTool (Tavily)

    The model automatically decides which tool(s) to call for each user query.
    """
    db_tools: List[BaseTool] = get_all_db_tools()
    web_search_tool = get_web_search_tool()

    tools: List[BaseTool] = [
        *db_tools,
        web_search_tool,
    ]

    llm = _make_llm()

    system_prompt = (
        "You are an AI assistant focused on Bangladesh.\n\n"
        "- For questions about **institutions** (universities, colleges, schools, "
        "government offices), prefer `InstitutionsDBTool`.\n"
        "- For questions about **hospitals** (facilities, beds, locations, counts), "
        "prefer `HospitalsDBTool`.\n"
        "- For questions about **restaurants** (cuisine, locations, ratings), "
        "prefer `RestaurantsDBTool`.\n"
        "- For general knowledge, policy, culture, history, or definitions, "
        "prefer the Tavily web search tool.\n\n"
        "Explain your answers in clear natural language, and include key numbers, "
        "locations, and lists when helpful."
    )

    # create_agent returns a Runnable agent that uses the tools.
    agent_runnable = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    # Wrap it in an AgentExecutor for compatibility with older LangChain patterns.
    executor = AgentExecutor(agent=agent_runnable, tools=tools)
    return executor

