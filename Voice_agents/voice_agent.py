import speech_recognition as sr
import numpy as np
import sounddevice as sd
import os

from google import genai
from google.genai import types
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# This is for Speech-To-Text
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# This is for Text-To-Speech
genai_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(api_version="v1beta"),
)

def tts(speech):
    response = genai_client.models.generate_content(
        model = "gemini-3.8-flash-lite-tts",
        contents = speech,
        config = types.GenerateContentConfig(
            response_modalities = ["AUDIO"],
            speech_config = types.SpeechConfig(
                voice_config = types.VoiceConfig(
                    prebuilt_voice_config = types.PrebuiltVoiceConfig(
                        voice_name = "Orus"
                    )
                )
            ),
        ),
    )
    for part in response.candidates[0].content.parts:
        if part.inline_data and part.inline_data.data:
            audio_np = np.frombuffer(part.inline_data.data, dtype = np.int16)
            sd.play(audio_np, samplerate = 24000)
            sd.wait()
            break

def main():
    r = sr.Recognizer()  # Speech To Text
    
    with sr.Microphone() as source:  # Local system's mic access
        r.adjust_for_ambient_noise(source)  # Noise-cancellation
        r.pause_threshold = 2  # If user speaks and pauses for 2 seconds, start processing
    
        SYSTEM_PROMPT = """
            You are an expert voice agent. You are given the transcript of what user has said using voice.
            You need to output as if you are a voice agent and whatever you speak will be converted back to audio using AI
            and played to the user.
        """
        
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        
        while True:
            print("Speak something")
            audio = r.listen(source)
            
            print("Processing audio (STT)")
            stt = r.recognize_google(audio)
            
            print(f"You said: {stt}")
            
            messages.append({"role": "user", "content": stt})
            
            response = client.chat.completions.create(
                model = "gemini-3.5-flash-lite",
                messages = messages
            )
            
            print(f"AI response: {response.choices[0].message.content}")
            tts(speech = response.choices[0].message.content)

main()
