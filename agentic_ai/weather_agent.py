from openai import OpenAI
from dotenv import load_dotenv
import os
import requests

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

def get_weather(city):
    url = f"https://wttr.in/{city.lower()}?format=%C+%t"
    response = requests.get(url)
    
    if response.status_code == 200:
        return f"The weather of {city.lower()} is {response.text.lower()}"
    
    return "Something went wrong"

def main():
    user_query = input("> ")
    
    response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "user", "content": user_query}
    ]
)
    
    print({response.choices[0].message.content})
    
print(get_weather("Mumbai"))

# As an example, using the above code, the current temperature can't be accessed as the LLMs are trained on existing data, not current.
# https://wttr.in/%7Bcity%7D?format=%C+%t - URL for weather update
