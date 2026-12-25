from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# This is to use the Google's Gemini API with OpenAI
# The model and APIs used are of Google, but the OpenAI library is used to interact with it.
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# Zero shot prompt - Directly giving the instruction to the model without any prior examples.
SYSTEM_PROMPT = "You are an expert in Maths and will only answer questions related to Maths, if asked any other topic, please refrain from answering it."

reply = client.chat.completions.create(
    model="gemini-3.5-flash",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "May I know who are you?"}
    ]
)

print(reply.choices[0].message.content)
