from typing import Literal
from typing_extensions import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
import os
from dotenv import load_dotenv

load_dotenv()
gen_api = os.getenv("GEMINI_API_KEY")
tav_api = os.getenv("TAVILY_API_KEY")

LLM = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    google_api_key=gen_api,
)

search_tool = TavilySearch(max_results=5)

research_agent = create_agent(
    model=LLM,
    tools=[search_tool],
    system_prompt="""You are a professional research agent.
Search the web for related information.
Examine the results and summarize important facts.
Include source URLs when available.
Never invent search results.""",
)


class RouteDecision(BaseModel):
    next: Literal["researcher", "analyst", "writer", "FINISH"] = Field(
        description="Next worker to execute"
    )


super_llm = LLM.with_structured_output(RouteDecision)


class State(TypedDict):
    topic: str
    research: str
    analysis: str
    report: str
    next: str


def researcher(state: State):
    print("\nResearcher searching the web...")
    result = research_agent.invoke(
        {"messages": [HumanMessage(content=f"Search the topic: {state['topic']}")]}
    )
    return {"research": result["messages"][-1].content}


def analyst(state: State):
    print("\nAnalyst is working...")
    response = LLM.invoke(
        [
            SystemMessage(
                content="""You are an expert analyst.
Analyze the research.
Identify important insights, advantages, and practical applications."""
            ),
            HumanMessage(content=state["research"]),
        ]
    )
    return {"analysis": response.content}


def writer(state: State):
    print("\nWriter preparing the report...")
    response = LLM.invoke(
        [
            SystemMessage(
                content="""You are a professional report writer.
Create a clear report with headings.
Use easy English."""
            ),
            HumanMessage(
                content=f"""Topic: {state['topic']}

Research:
{state['research']}

Analysis:
{state['analysis']}"""
            ),
        ]
    )
    return {"report": response.content}


def supervisor(state: State):
    response = super_llm.invoke(
        [
            SystemMessage(
                content="""You manage three workers:
- researcher: searches the web.
- analyst: analyzes research.
- writer: creates a report.

Workflow:
- If research is empty, choose researcher.
- Else if analysis is empty, choose analyst.
- Else if report is empty, choose writer.
- Otherwise choose FINISH."""
            ),
            HumanMessage(
                content=f"""Research: {state['research']}
Analysis: {state['analysis']}
Report: {state['report']}"""
            ),
        ]
    )
    print("\nSupervisor selected:", response.next)
    return {"next": response.next}


def route(state: State):
    return state["next"]


builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", researcher)
builder.add_node("analyst", analyst)
builder.add_node("writer", writer)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    route,
    {
        "researcher": "researcher",
        "analyst": "analyst",
        "writer": "writer",
        "FINISH": END,
    },
)
builder.add_edge("researcher", "supervisor")
builder.add_edge("analyst", "supervisor")
builder.add_edge("writer", "supervisor")

graph = builder.compile()

result = graph.invoke(
    {
        "topic": "Recent developments in Agentic AI",
        "research": "",
        "analysis": "",
        "report": "",
        "next": "",
    }
)
print(result["report"])
