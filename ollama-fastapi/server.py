from fastapi import FastAPI, Body
from ollama import Client

# to run fastapi, fastapi dev <file_name>

app = FastAPI()
client = Client(
    host = "http://localhost:11434/",  # Ollama is running on the given port within Docker
)

# Within Docker, ollama runs on the port 11434, which has the gemma:2b model installed.
# FastAPI (port 8080) and Open WebUI (3000) both connect to Ollama independently.

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/contact")
def read_root():
    return {"email": "girish.shetiya@gmail.com"}

@app.post("/chat")
def chat(
    message: str = Body(..., description = "The Message")
):
    response = client.chat(
        model = "gemma:2b", # The one which is installed on local system / Open WebUI / Ollama within Docker
        messages = [
            {"role": "user", "content": message}
        ]
    )
    
    return {"response": response.message.content}
