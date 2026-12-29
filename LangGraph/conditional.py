from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from typing import Optional, Literal
import os

load_dotenv()

client = OpenAI(
    api_key = os.getenv("GEMINI_API_KEY"),
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
)

class State(TypedDict):
    user_query: str
    llm_output: Optional[str]
    is_good: Optional[bool]

def chatbot(state):
    print("Chatbot Node", state)
    response = client.chat.completions.create(
    model = "gemini-3.5-flash-lite",
    messages = [
        {"role": "user", "content": state.get("user_query")}
    ]
)
    state["llm_output"] = response.choices[0].message.content
    return state

def chatbot_gemini(state):
    print("Chatbot Gemini Node", state)
    response = client.chat.completions.create(
    model = "gemini-3.5-flash-lite",
    messages = [
        {"role": "user", "content": state.get("user_query")}
    ]
)
    state["llm_output"] = response.choices[0].message.content
    return state

def endnode(state):
    print("End Node", state)
    return state

def evaluate_response(state):  #  -> Literal["chatbot_gemini", "endnode"] - not necessary
    print("Evaluate Response Node", state)
    if False:
        return "endnode"
    
    return "chatbot_gemini"
    
graph_builder = StateGraph(State)

graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("chatbot_gemini", chatbot_gemini)
graph_builder.add_node("endnode", endnode)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", evaluate_response)  # The evaluate_response should be an actual node, NOT STRING in case of conditional edge

graph_builder.add_edge("chatbot_gemini", "endnode")
graph_builder.add_edge("endnode", END)

graph = graph_builder.compile()

updated_state = graph.invoke(State({"user_query": "Hey, What is 2 + 2"}))
print(updated_state)

# O/p: Keeping the condition as False
# Chatbot Node {'user_query': 'Hey, What is 2 + 2'}
# Evaluate Response Node {'user_query': 'Hey, What is 2 + 2', 'llm_output': 'Hey! 2 + 2 is 4.'}
# Chatbot Gemini Node {'user_query': 'Hey, What is 2 + 2', 'llm_output': 'Hey! 2 + 2 is 4.'}
# End Node {'user_query': 'Hey, What is 2 + 2', 'llm_output': 'Hey! 2 + 2 is 4.'}
# {'user_query': 'Hey, What is 2 + 2', 'llm_output': 'Hey! 2 + 2 is 4.'}
