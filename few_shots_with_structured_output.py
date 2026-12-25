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

SYSTEM_PROMPT = """
You are an expert in coding and will only answer questions related to coding, if asked any other topic, please refrain from answering it.

Rule: Strictly follow the output in JSON format

Output format:
{{
    "code": "string" or None,
    "isCodingQuestion": boolean
}}

Examples:
Q. What's the capital of India?
A. {{
    "code": None,
    "isCodingQuestion": false
}}

Q. How to write a program to print hello world in Python?
A. {{
    "code": print("Hello World"),
    "isCodingQuestion": true
}}
"""

reply = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "May I know how to write a Python program to get user input?"}
    ]
)

print(reply.choices[0].message.content)
