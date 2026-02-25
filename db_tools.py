from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits.sql.base import create_sql_agent


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def _default_model_name() -> str:
    return os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")


def _make_llm():
    """Create the LLM used inside the SQL agents."""
    return ChatOpenAI(
        model=_default_model_name(),
        temperature=0,
    )


@lru_cache(maxsize=1)
def _institutions_db() -> SQLDatabase:
    db_path = DATA_DIR / "institutions.db"
    return SQLDatabase.from_uri(f"sqlite:///{db_path}")


@lru_cache(maxsize=1)
def _hospitals_db() -> SQLDatabase:
    db_path = DATA_DIR / "hospitals.db"
    return SQLDatabase.from_uri(f"sqlite:///{db_path}")


@lru_cache(maxsize=1)
def _restaurants_db() -> SQLDatabase:
    db_path = DATA_DIR / "restaurants.db"
    return SQLDatabase.from_uri(f"sqlite:///{db_path}")


def _make_sql_agent(db: SQLDatabase):
    """
    Create a SQL agent for a given database.

    The agent:
    - inspects the schema
    - writes SQL queries
    - executes them
    - returns a natural language answer
    """
    llm = _make_llm()
    return create_sql_agent(
        llm=llm,
        db=db,
        verbose=False,
        top_k=20,
    )


@tool("InstitutionsDBTool")
def institutions_db_tool(question: str) -> str:
    """
    Answer questions about Bangladeshi institutions using a SQLite database.

    Use this for:
    - universities, colleges, schools
    - government institutions
    - counts and filters by location, type, etc.
    """
    db = _institutions_db()
    agent = _make_sql_agent(db)
    result = agent.invoke({"input": question})
    # create_sql_agent returns a dict-like output with 'output' key
    return result.get("output", str(result))


@tool("HospitalsDBTool")
def hospitals_db_tool(question: str) -> str:
    """
    Answer questions about Bangladeshi hospitals using a SQLite database.

    Use this for:
    - hospital names and locations
    - bed capacity, doctors, facilities
    - counts and statistics by city or division
    """
    db = _hospitals_db()
    agent = _make_sql_agent(db)
    result = agent.invoke({"input": question})
    return result.get("output", str(result))


@tool("RestaurantsDBTool")
def restaurants_db_tool(question: str) -> str:
    """
    Answer questions about Bangladeshi restaurants using a SQLite database.

    Use this for:
    - restaurant names and addresses
    - cuisine types, ratings, price ranges
    - filters by city, area, or food item (e.g., biryani)
    """
    db = _restaurants_db()
    agent = _make_sql_agent(db)
    result = agent.invoke({"input": question})
    return result.get("output", str(result))


def get_all_db_tools():
    """Return the three DB tools as a list for easy registration."""
    return [institutions_db_tool, hospitals_db_tool, restaurants_db_tool]

