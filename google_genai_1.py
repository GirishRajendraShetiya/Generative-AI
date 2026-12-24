from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client()

interaction = client.interactions.create(
    model="gemini-3.5-flash",
    input="Hi, I'm Girish Shetiya! How are you doing today!"
)
print(interaction.output_text)
