from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    api_key = os.getenv("GEMINI_API_KEY"),
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
)

response = client.chat.completions.create(
    model = "gemini-3.5-flash-lite",
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Generate a caption for this image in about 50 words"},
                {"type": "image_url", "image_url": {"url": "https://images.pexels.com/photos/33349204/pexels-photo-33349204.jpeg"}}
            ]
        }
    ]
)

print(response.choices[0].message.content)
