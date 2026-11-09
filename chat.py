import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "qwen/qwen3.8-27b"

messages = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant. Answer questions clearly."
    }
]

print("Groq Chatbot")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    messages.append({
        "role": "user",
        "content": user_input
    })

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.7,
        max_completion_tokens=1000
    )

    answer = response.choices[0].message.content

    print(f"\nGroq: {answer}\n")

    messages.append({
        "role": "assistant",
        "content": answer
    })