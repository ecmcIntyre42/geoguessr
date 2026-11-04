
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-3.8-flash"

try:
    print("Connecting to Gemini...")

    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    client = genai.Client(api_key=API_KEY)

    print("Gemini API connection initialized!")

    # Check model availability
    print(f"\nChecking model {MODEL}...")

    models = client.models.list()

    available_models = [
        model.name.replace("models/", "")
        for model in models
    ]

    if MODEL not in available_models:
        print(f"Model {MODEL} is not available.")
        print("\nAvailable Gemini models:")
        for model in available_models:
            print(model)

    else:
        print(f"Model {MODEL} is available!")

        # Test text generation
        print(f"\nTesting {MODEL}...")

        response = client.models.generate_content(
            model=MODEL,
            contents="Say 'Gemini is working' if you can read this."
        )

        print("\nSUCCESS!")
        print(response.text)

except Exception as e:
    print("\nGemini test failed:")
    print(type(e).__name__, e)
