
import os

from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END

# Set GROQ_API_KEY in your environment before running.
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3
)


# 1. Define the graph state
class BakeryState(TypedDict):
    message: str
    intent: str
    reply: str


# 2. Define possible customer intents
class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = wants to buy or book cakes; "
            "faq = asks about prices, timings or policies; "
            "other = greetings or anything unrelated to the bakery"
        )
    )


# 3. Structured-output classifier
classifier = llm.with_structured_output(Intent)


# 4. Specialist agent instructions
FAQ_PROMPT = """
You answer questions for Sweet Crumbs Home Bakery.

Use get_price for prices,
is_open for timings and search_faq for policies.
Never guess.

If the answer isn't found, say
"I'll check with the owner."

Under 50 words.
"""

ORDER_PROMPT = """
You take cake orders for Sweet Crumbs Home Bakery.

Use get_price for totals.

Before log_order, make sure you have name, item,
quantity and pickup date. Ask for anything missing.

After saving, read the order back.
Under 60 words.
"""


# 5. Create specialist agents
# These tools come from your Day 4 and Day 5 code.
faq_agent = create_agent(
    model=llm,
    tools=[search_faq, get_price, is_open],
    system_prompt=FAQ_PROMPT
)

order_agent = create_agent(
    model=llm,
    tools=[get_price, log_order],
    system_prompt=ORDER_PROMPT
)


# 6. Classify customer message
def classify(state: BakeryState) -> dict:
    return {
        "intent": classifier.invoke(
            state["message"]
        ).intent
    }


# 7. Invoke the selected specialist agent
def ask_agent(agent, message: str) -> str:
    result = agent.invoke({
        "messages": [
            {"role": "user", "content": message}
        ]
    })

    return result["messages"][-1].content


# 8. Workflow nodes
def answer_faq(state: BakeryState) -> dict:
    return {
        "reply": ask_agent(
            faq_agent,
            state["message"]
        )
    }


def take_order(state: BakeryState) -> dict:
    return {
        "reply": ask_agent(
            order_agent,
            state["message"]
        )
    }


def other(state: BakeryState) -> dict:
    return {
        "reply": (
            "Hello from Sweet Crumbs! I can help with "
            "cakes, prices, orders and our policies."
        )
    }


# 9. Route based on classified intent
def route(state: BakeryState) -> str:
    return state["intent"]


# 10. Build LangGraph workflow
builder = StateGraph(BakeryState)

builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("order", take_order)
builder.add_node("other", other)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route,
    {
        "order": "order",
        "faq": "faq",
        "other": "other"
    }
)

builder.add_edge("faq", END)
builder.add_edge("order", END)
builder.add_edge("other", END)


# 11. Compile the graph
graph = builder.compile()


# 12. Test messages
tests = [
    "Do you deliver to my area?",
    "I'm Ravi, book 2 eggless plum cakes for 24 Dec",
    "Good morning!",
    "Is the plum cake nut-free?"
]

for msg in tests:
    print("\nCustomer:", msg)

    for step in graph.stream(
        {"message": msg},
        stream_mode="updates"
    ):
        print("  ", step)
