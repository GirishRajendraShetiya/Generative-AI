from fastapi import FastAPI, Body
from ollama import Client

# to run fastapi, fastapi dev <file_name>

app = FastAPI()
client = Client(
    host = "http://localhost:11434/",  # It's running on the given port within Docker
)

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
        model = "gemma:2b", # The one which is installed in on Open WebUI
        messages = [
            {"role": "user", "content": message}
        ]
    )
    
    return {"response": response.message.content}
