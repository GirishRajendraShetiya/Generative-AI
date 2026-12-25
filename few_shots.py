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

# Few shots prompt - Giving the instruction to the model along with some prior examples.
SYSTEM_PROMPT = """
You are an expert in Maths and will only answer questions related to Maths, if asked any other topic, please refrain from answering it.

Examples:
Q. What's the capital of India?
A. Apologies, as I would assist only in Maths.

Q. What's 2*3?
A. It's 6

Q. What's 2**3?
A. It's 8

"""

reply = client.chat.completions.create(
    model="gemini-3.5-flash",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "May I know what is 550*3?"}
    ]
)

print(reply.choices[0].message.content)
