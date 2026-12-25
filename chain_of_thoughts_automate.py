from openai import OpenAI
from dotenv import load_dotenv
import os
import json

load_dotenv()

# This is to use the Google's Gemini API with OpenAI
# The model and APIs used are of Google, but the OpenAI library is used to interact with it.
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

SYSTEM_PROMPT = """
You're an expert AI Assistant in resolving user queries using chain of thought.
You work on START, PLAN and OUTPUT steps.
You need to first PLAN what needs to be done. The PLAN could have multiple steps.
Once you think enough PLAN has been done, finally the OUTPUT can be presented to the user.

Rules:
Strictly follow the given JSON output format.
Run only one step at a time.
Sequence of steps is START (where the user provides the input), PLAN (could be done multiple times based on the scenario) and finally the OUTPUT (which can be displayed to the user).

Output JSON format: {"step": "START" | "PLAN" | "OUTPUT", "content": "string"}

Example:
START: Can you solve 2 + 3 * 5 / 10
PLAN: {"step": "PLAN", "content": "Seems like the user is interested in Maths"}
PLAN: {"step": "PLAN", "content": "Looking into the problem, need to solve using the BODMAS rule"}
PLAN: {"step": "PLAN", "content": "Yes, using here the BODMAS rule is correct"}
PLAN: {"step": "PLAN", "content": "first we must multiply 3 * 5, which is 15"}
PLAN: {"step": "PLAN", "content": "Now, the new equation is 2 + 15 / 10"}
PLAN: {"step": "PLAN", "content": "Now, we need to divide 15 by 10, which is 1.5"}
PLAN: {"step": "PLAN", "content": "The latest equation is 2 + 1.5"}
PLAN: {"step": "PLAN", "content": "Now, need to add 2 + 1.5, which is 3.5"}
PLAN: {"step": "PLAN", "content": "Great, we've solved this and the answer is 3.5"}
OUTPUT: {"step": "OUTPUT", "content": "The final answer is 3.5"}
"""

message_history = [
    {"role": "system", "content": SYSTEM_PROMPT},
]

user_query = input("👉🏻 ")
message_history.append({"role": "user", "content": user_query})

while True:
    reply = client.chat.completions.create(
        model = "gemini-3.5-flash-lite",
        response_format = {"type": "json_object"},
        messages = message_history
    )

    raw_result = reply.choices[0].message.content
    message_history.append({"role": "assistant", "content": raw_result})
    
    parsed_result = json.loads(raw_result)
    
    if parsed_result.get("step") == "START":
        print("🔥 ", parsed_result.get("content"))
        message_history.append({"role": "user", "content": "Proceed to the next step."})
        continue

    if parsed_result.get("step") == "PLAN":
        print("🧠 ", parsed_result.get("content"))
        message_history.append({"role": "user", "content": "Proceed to the next step."})
        continue

    if parsed_result.get("step") == "OUTPUT":
        print("🏁 ", parsed_result.get("content"))
        break

# reply = client.chat.completions.create(
#     model="gemini-3.5-flash-lite",
#     response_format={"type": "json_object"},
#     messages=[
#         {"role": "system", "content": SYSTEM_PROMPT},
#         {"role": "user", "content": "May I know the answer of 3 + 5 / 15 * 10?"},
        
#         # Manually adding the messages to history
#         {"role": "assistant", "content": json.dumps({"step": "START", "content": "May I know the answer of 3 + 5 / 15 * 10?"})},
#         {"role": "assistant", "content": json.dumps({"step": "PLAN", "content": "The user wants to solve the arithmetic expression 3 + 5 / 15 * 10 using the standard order of operations (PEMDAS/BODMAS)."})},
#         {"role": "assistant", "content": json.dumps({"step": "PLAN", "content": "According to the order of operations, multiplication and division have equal precedence and should be evaluated from left to right."})},
#         {"role": "assistant", "content": json.dumps({"step": "PLAN", "content": "First, evaluate the division part from left to right: 5 / 15 equals 1/3 or approximately 0.3333."})},
#         {"role": "assistant", "content": json.dumps({"step": "PLAN", "content": "Next, multiply the result by 10: (1/3) * 10 = 10/3, which is approximately 3.3333."})},
#         {"role": "assistant", "content": json.dumps({"step": "PLAN", "content": "Now substitute the result back into the expression: 3 + (10/3)."})},
#         {"role": "assistant", "content": json.dumps({"step": "OUTPUT", "content": "The final answer is 19/3 or approximately 6.33."})},        
#         {"role": "user", "content": "Proceed to the next step."}  # This is IMPORTANT as it tells the LLM to proceed further every time.
        
#     ]
# )

# print(reply.choices[0].message.content)
