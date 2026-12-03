import os
from dataclasses import dataclass
from typing import Annotated 
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage,ToolMessage,SystemMessage
from langgraph.store.memory import InMemoryStore
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.runtime import Runtime
load_dotenv()
api_key=os.getenv("GEMINI_API_KEY")
llm=ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)
@dataclass
class Context:
    user_id:str
    
class AgentState(TypedDict):
    messages:Annotated[list,add_messages]
    
store=InMemoryStore()
store.put(
    ("user_id","farman"),
    "preferences",{
        "programming_language":"java",
        "learning_style":"simple_english"
    }
)
def assistant_node(state:AgentState,runtime:Runtime[Context]):
    user_id=runtime.store.user_id
    memory=runtime.store.get(
        ("user_id",user_id),
        "preferences"
    )
    preferences=memory.value if memory else {}
    language=preferences.get(
        "programming_language","not_specified"
    )
    style=preferences.get(
        ("learning_style","not_specified")
    )
    system_message=SystemMessage(
        content=f"""
         You are a personal AI assistant.

        User's preferred programming language: {language}
        User's preferred explanation style: {style}

        Use these preferences when answering.
        """
        
    )
    response=llm.invoke([system_message]+state["messages"])
    return {"messages":[response]}

builder=StateGraph(AgentState)
builder.add_node("assistant",assistant_node)
builder.add_edge(START,"assistant")
builder.add_edge("assistant",END)
with SqliteSaver.from_conn_string("combined_memory.db") as memory:
    graph=builder.compile(checkpointer=memory,store=store)
    config1={
        "configurable":{
            "thread_id":"convo_1"
        }
    }
    result1=graph.invoke({
        "messages":HumanMessage(content="My name is farman Ibrahim")
        
    },
     config=config1,
     context=Context(user_id="farman")                    
    )
    print(result1["messages"][-1].content)
    
