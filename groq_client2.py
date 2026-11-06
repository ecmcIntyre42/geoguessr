import os
import time
import base64
import json

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")

client = Groq(api_key=API_KEY)

MODEL = "qwen/qwen3.8-27b"

PROMPT = """
You are an expert GeoGuessr player.

Analyze this GeoGuessr screenshot and identify the most likely real-world location.

Determine:
1. The most likely country.
2. The most likely region, city, or general geographic area.
3. Estimated latitude and longitude of the location shown.

Consider all useful geographic clues:
- Language, writing systems and recognizable characters
- Currency
- Driving side
- Flags and website domains
- Phone prefixes
- Vehicle registration plates
- Road markings 
- Street signs
- Traffic and directional signs
- Bollards 
- Chevron signs
- Utility poles
- 
- Landscape and terrain 
- Vegetation and crops
- Architecture and buildings
- Geological features and topography
- Google Street View coverage and known GeoGuessr locations
- Google Street view camera generations
- Google cars


TEXT AND SIGN ANALYSIS:
- Only interpret text that is clearly legible.
- Never reconstruct blurry or missing letters.
- Do not invent signs or geographic details.
- Never rely on one uncertain clue alone.

REASONING:
- Base predictions on visible evidence.
- Consider multiple clues together.
- Distinguish reliable clues from uncertain ones.
- Do not invent specific cities or locations without supporting evidence.
- If the exact location is uncertain, estimate coordinates for the most likely general area.
- Coordinates must be decimal degrees.
- Latitude must be between -90 and 90.
- Longitude must be between -180 and 180.
- Do not simply return the country's capital coordinates.
- Do not claim coordinate precision that the image does not support.

Return ONLY a valid JSON object in this exact format:

{
    "country": "Most likely country",
    "location": "Most likely city, region, or general area",
    "latitude": 0.0,
    "longitude": 0.0,
    "reason": "Brief explanation of visible clues",
    "confidence": "High, Medium, or Low"
}
"""


def analyze_image(image_bytes):

    start = time.time()

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    if image_bytes.startswith(b"\x89PNG"):
        mime_type = "image/png"
    elif image_bytes.startswith(b"RIFF"):
        mime_type = "image/webp"
    else:
        mime_type = "image/jpeg"

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": PROMPT
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_base64}"
                        }
                    }
                ]
            }
        ],
        temperature=0,
        max_completion_tokens=250,
        reasoning_effort="none"
    )

    result = response.choices[0].message.content.strip()

    print("AI response:", repr(result))
    print(f"Processing time: {time.time() - start:.2f} seconds")

    if not result:
        raise ValueError("Groq returned an empty response.")

    # Parse JSON response
    try:
        # Handle accidental Markdown code fences
        result = result.replace("```json", "").replace("```", "").strip()

        data = json.loads(result)

        # Validate coordinates
        latitude = float(data["latitude"])
        longitude = float(data["longitude"])

        if not (-90 <= latitude <= 90):
            raise ValueError("Invalid latitude returned by Groq.")

        if not (-180 <= longitude <= 180):
            raise ValueError("Invalid longitude returned by Groq.")

        data["latitude"] = latitude
        data["longitude"] = longitude

        return data

    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"Could not parse Groq's JSON response: {result}") from e