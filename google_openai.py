from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# This is to use the Google's Gemini API with OpenAI
# The model and APIs used are of Google, but the OpenAI library is used to interact with it.
client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

reply = client.chat.completions.create(
    model="gemini-helium",
    messages=[
        {"role": "user", "content": "May I know who are you?"}
    ]
)

print(reply.choices[0].message.content)
