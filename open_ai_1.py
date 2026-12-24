from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # To load the environment variables from a .env file, here, it's used to load the OPENAI_API_KEY

client = OpenAI()

response = client.chat.completions.create(
    model = "gpt-4o-mini",
    messages = [
        {"role": "user", "content": "Hey There!"}
    ]
)

print(response)
