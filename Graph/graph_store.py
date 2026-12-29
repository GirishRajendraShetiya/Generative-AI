from mem0 import Memory
import os
from dotenv import load_dotenv
from openai import OpenAI
import json

load_dotenv()

client = OpenAI(
    api_key = os.getenv("GEMINI_API_KEY"),
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
)

config = {
    "version": "v1.1",
    "embedder": {
        "provider": "openai",
        "config": {
            "model": "gemini-embedding-001",
            "api_key": os.getenv("GEMINI_API_KEY"),
            "openai_base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            }
        },
    "llm": {
        "provider": "openai",
        "config": {
            "model": "gemini-3.5-flash-lite",
            "api_key": os.getenv("GEMINI_API_KEY"),
            "openai_base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        }
    },
    "graph_store": {
        "provider": "neo4j",
        "config": {
            "url": "neo4j+s://07ea43bd.databases.neo4j.io",
            "username": "07ea43bd",
            "pasword": "VDfatxhb_QkIUiaO_cFV5otLnvy_c9zQLmYN7XT9x1Y"
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
        "host": "localhost",
        "port": 6333,
        "embedding_model_dims": 3072
        }
    }
}

mem_client = Memory.from_config(config)

while True:
    user_query = input("> ")

    search_memory = mem_client.search(query = user_query, filters={"user_id": "girish_shetiya"})

    memories = [
        f"ID: {mem.get("id")}\nMemory: {mem.get("memory")}" for mem in search_memory.get("results")
    ]
    
    print("Found memories: ", memories)
    
    SYSTEM_PROMPT = f"""
        Here is the context about the user:
        {json.dumps(memories)}
    """

    response = client.chat.completions.create(
        model = "gemini-3.5-flash-lite",
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ]
    )

    ai_response = response.choices[0].message.content
    print(f"AI Response: {ai_response}")

    mem_client.add(
        user_id = "girish_shetiya",
        messages = [
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": ai_response}
        ]
    )

    print("Memory has been saved.")
