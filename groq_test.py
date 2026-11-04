
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "qwen/qwen3.8-27b"

try:
    print("Connecting to Groq...")

    if not API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")

    client = Groq(api_key=API_KEY)

    # Test API connection
    models = client.models.list()
    print("Groq connection successful!")

    # Check model availability
    available_models = [m.id for m in models.data]

    if MODEL not in available_models:
        print(f"\nModel {MODEL} is not available.")
    else:
        print(f"\nModel {MODEL} is available!")

        # Test text generation
        print(f"\nTesting {MODEL}...")

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "Say 'Groq is working' if you can read this."
                }
            ],
            temperature=0,
            max_completion_tokens=50
        )

        print("\nSUCCESS!")
        print(response.choices[0].message.content)

except Exception as e:
    print("\nGroq test failed:")
    print(type(e).__name__, e)
