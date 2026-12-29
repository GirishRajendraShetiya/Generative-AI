from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import AnyMessage,add_messages
from typing import Annotated,List
from typing_extensions import TypedDict
import os

# To give our chatbot memory, LangGraph’s MemorySaver checkpointer will be used and a thread_id to persist state across invocations.
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]

client = ChatOpenAI(
    model="gemini-3.5-flash-lite",
    api_key = os.getenv("GEMINI_API_KEY"),
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
)

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "{system_message}"),
        MessagesPlaceholder("messages")
    ]
)
llm_model = prompt_template | client  # As the pipe symbol is used, OpenAI can't be used above, instead, ChatOpenAI needs to be used.

graph_builder=StateGraph(State)

def ChatNode(state:State)->State:
    system_message="You are an assistant"
    state["messages"]=llm_model.invoke({"system_message":system_message,"messages":state["messages"]})
    return state

graph_builder.add_node("chatnode",ChatNode)
graph_builder.add_edge(START,"chatnode")
graph_builder.add_edge("chatnode",END)
# graph=graph_builder.compile()

graph = graph_builder.compile(checkpointer=MemorySaver())

config={"configurable":{"thread_id":1}}

# First input
input_state={"messages":["My name is girish"]}
# response_state=graph.invoke(input_state)
response_state=graph.invoke(input_state, config = config)
for message in response_state["messages"]:
    message.pretty_print()

# Second input
input_state={"messages":["Who am i?"]}
# response_state=graph.invoke(input_state)
response_state=graph.invoke(input_state, config = config)
for message in response_state["messages"]:
    message.pretty_print()

state_history = graph.get_state_history(config)
for state in state_history:
    print(state)
