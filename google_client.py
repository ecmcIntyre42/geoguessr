
import os
import time
import mimetypes

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from your .env file.")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.8-flash"

PROMPT = """
Look at this GeoGuessr screenshot.
Identify the most likely country.
Respond with ONLY the country name.
"""

def analyze_image(image_bytes):

    start = time.time()

    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type="image/jpeg"
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=PROMPT),
                    image_part
                ]
            )
        ],
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=50
        )
    )

    result = (response.text or "").strip()

    print("Gemini response:", repr(result))
    print(f"Processing time: {time.time() - start:.2f} seconds")

    if not result:
        raise ValueError(
            "Gemini returned an empty response. Check the API response."
        )

    return {"country": result}
