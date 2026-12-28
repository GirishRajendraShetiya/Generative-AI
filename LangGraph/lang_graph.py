from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    messages: Annotated[list, add_messages]

# state = {messages: ["Hi"]}
# node runs = chatbot(state: ["Hi"]) -> ["Hi, This is a message from the ChatBot node"]
# state = {messages: ["Hi", "Hi, This is a message from the ChatBot node"]}

def chatbot(state):
    print("\nInside the chatbot node", state)
    return {"messages": ["Hi, This is a message from the ChatBot node"]}

def samplenode(state):
    print("\nInside the sameplenode node", state)
    return {"messages": ["Samplenode message"]}

graph_builder = StateGraph(State)

graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("samplenode", samplenode)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", "samplenode")
graph_builder.add_edge("samplenode", END)

# (START) -> chatbot -> samplenode -> (END)

graph = graph_builder.compile()

updated_state = graph.invoke(State({"messages": ["Hi, My name is Girish Shetiya"]}))  # This is the initial state
print(f"\nUpdated state: {updated_state}")
