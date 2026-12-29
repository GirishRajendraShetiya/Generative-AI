import speech_recognition as sr
import numpy as np
import sounddevice as sd

from google import genai
from google.genai import types

from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional

import os, json, requests
import subprocess

load_dotenv()

# This is to use the Google's Gemini API with OpenAI
# The model and APIs used are of Google, but the OpenAI library is used to interact with it.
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

def run_command(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        return result.stdout or "Command executed successfully."
    return f"Error (exit code {result.returncode}): {result.stderr}"

def write_file(input_str):
    # Expects a JSON string like: {"path": "todo_app/index.html", "content": "..."}
    try:
        data = json.loads(input_str)
        path = data["path"]
        content = data["content"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {path}"
    except Exception as e:
        return f"Error writing file: {e}"

def get_weather(city):
    url = f"https://wttr.in/{city.lower()}?format=%C+%t"
    response = requests.get(url)
    
    if response.status_code == 200:
        return f"The weather of {city.lower()} is {response.text.lower()}"
    
    return "Something went wrong"

available_tools = {
    "get_weather": get_weather,
    "run_command": run_command,
    "write_file": write_file,
}

SYSTEM_PROMPT = """
You're an expert AI Assistant in resolving user queries using chain of thought.
You work on START, PLAN and OUTPUT steps.
You need to first PLAN what needs to be done. The PLAN could have multiple steps.
Once you think enough PLAN has been done, finally the OUTPUT can be presented to the user.
You can also call a tool if required from the list of available tools.
For every tool call, wait for the observe step which is the output from the called tool.

Rules:
Strictly follow the given JSON output format.
Run only one step at a time.
Sequence of steps is START (where the user provides the input), PLAN (could be done multiple times based on the scenario) and finally the OUTPUT (which can be displayed to the user).

Output JSON format: {"step": "START" | "PLAN" | "OUTPUT" | "TOOL", "content": "string", "tool": "string", "input": "string"}

Available tools:
get_weather - takes the city name as an input string and returns the weather information of that city.
run_command - takes the system linux command as a string and executes the command on user's system and returns the output from that command.

write_file - creates or overwrites a file with content. Input must be a valid JSON string: '{"path": "folder/filename", "content": "file contents"}'. Always prefer this over run_command when creating or editing files.

Example 1:
START: Can you solve 2 + 3 * 5 / 10
PLAN: {"step": "START", "content": "Seems like the user is interested in Maths"}
PLAN: {"step": "PLAN", "content": "Looking into the problem, need to solve using the BODMAS rule"}
PLAN: {"step": "PLAN", "content": "Yes, using here the BODMAS rule is correct"}
PLAN: {"step": "PLAN", "content": "first we must multiply 3 * 5, which is 15"}
PLAN: {"step": "PLAN", "content": "Now, the new equation is 2 + 15 / 10"}
PLAN: {"step": "PLAN", "content": "Now, we need to divide 15 by 10, which is 1.5"}
PLAN: {"step": "PLAN", "content": "The latest equation is 2 + 1.5"}
PLAN: {"step": "PLAN", "content": "Now, need to add 2 + 1.5, which is 3.5"}
PLAN: {"step": "PLAN", "content": "Great, we've solved this and the answer is 3.5"}
OUTPUT: {"step": "OUTPUT", "content": "The final answer is 3.5"}

Example 2:
START: What is the weather of Delhi?
PLAN: {"step": "START", "content": "Seems like the user is interested in knowing the weather of Delhi in India"}
PLAN: {"step": "PLAN", "content": "Let's see if we have any available tool from the list of available tools"}
PLAN: {"step": "PLAN", "content": "Great, we've get_weather tool available for this query."}
PLAN: {"step": "PLAN", "content": "I need to call the get_weather for Delhi as input for city"}
PLAN: {"step": "TOOL", "tool": "get_weather", "input": "delhi"}
PLAN: {"step": "OBSERVE", "tool": "get_weather", "content": "The weather of delhi is cloudy with 20 C"}
PLAN: {"step": "PLAN", "content": "I got the weather info about delhi"}
OUTPUT: {"step": "OUTPUT", "content": "The current weather in delhi is 20 C with some cloudy sky"}
"""

# Pydantic is used for data validation and structured LLM output
class MyOutputFormat(BaseModel):
    step: str = Field(..., description = "The ID of the step. Eg: PLAN, OUTPUT, TOOL")
    content: Optional[str] = Field(None, description = "The optional string content")
    tool: Optional[str] = Field(None, description = "The ID of the called tool")
    input: Optional[str] = Field(None, description = "The input parameter for the tool")

message_history = [
    {"role": "system", "content": SYSTEM_PROMPT},
]

r = sr.Recognizer()  # Speech To Text
    
with sr.Microphone() as source:  # Local system's mic access
    r.adjust_for_ambient_noise(source)  # Noise-cancellation
    r.pause_threshold = 2  # If user speaks and pauses for 2 seconds, start processing

    while True:
        print("Speak something")
        audio = r.listen(source)
        
        print("Processing audio (STT)")
        user_query = r.recognize_google(audio)
        message_history.append({"role": "user", "content": user_query})
        
        while True:
            reply = client.chat.completions.parse(
                model = "gemini-3.5-flash-lite",
                response_format = MyOutputFormat,
                messages = message_history
            )

            raw_result = reply.choices[0].message.content
            message_history.append({"role": "assistant", "content": raw_result})
            
            parsed_result = reply.choices[0].message.parsed
            
            if parsed_result.step == "START":
                print("🔥 ", parsed_result.content)
                message_history.append({"role": "user", "content": "Proceed to the next step."})
                continue

            if parsed_result.step == "PLAN":
                print("🧠 ", parsed_result.content)
                message_history.append({"role": "user", "content": "Proceed to the next step."})
                continue

            if parsed_result.step == "TOOL":
                tool_to_call = parsed_result.tool
                tool_input = parsed_result.input
                print("⚓ ", {tool_to_call}, {tool_input})
                
                tool_response = available_tools[tool_to_call](tool_input)  # The function get_weather() is invoked here
                message_history.append({"role": "user", "content": json.dumps(
                    {"step": "OBSERVE", "tool": tool_to_call, "input": tool_input, "output": tool_response}
                )})
                continue

            if parsed_result.step == "OUTPUT":
                print("🏁 ", parsed_result.content)
                tts(speech = parsed_result.content)
                break
