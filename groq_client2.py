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

Analyze the provided GeoGuessr screenshot and determine the most likely real-world location.

Determine:
1. The most likely country.
2. The most likely region, city, or general geographic area.
3. Estimated latitude and longitude of the location shown.

Consider all useful geographic clues:
- Language, writing systems and recognizable characters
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
- Landscape and terrain 
- Vegetation and crops
- Architecture and buildings
- Geological features and topography
- Google Street View coverage and known GeoGuessr locations
- Google Street view camera generations
- Google cars

Analyze the entire environment. Do not focus primarily on text or signs.
Give equal consideration to road infrastructure, vehicles, landscape,
vegetation, landscape, architecture, and other visible geographic features.
Use text as supporting evidence rather than the primary basis for
identifying a country.

TEXT AND SIGN ANALYSIS:
- Only interpret text that is clearly legible in the screenshot.
- Never guess, reconstruct, or fill in missing or blurry letters.
- Do not claim a sign contains a particular word unless the word is actually readable.
- If text is partially visible, use only the characters or words that can be confidently identified.
- Treat uncertain or partially unreadable text as unreliable evidence.
- Never determine a country's identity from a single sign or text clue.
- Cross-check readable text against other independent geographic clues,
  such as road markings, license plates, bollards, architecture, and vegetation.
- Do not let text override stronger contradictory visual evidence.
- If no text is clearly readable, continue identifying the location using
  other visible geographic features.

REASONING:
- Base predictions on visible evidence.
- Consider multiple independent clues together.
- Distinguish reliable clues from uncertain ones.
- Prioritize distinctive geographic features over generic observations.
- Consider alternative countries or regions when evidence conflicts.
- Do not invent objects, signs, or geographic features that are not visible.
- Do not invent specific cities or locations without supporting evidence.
- If the exact location is uncertain, estimate coordinates for the most likely general area.
- Coordinates must be decimal degrees.
- Latitude must be between -90 and 90.
- Longitude must be between -180 and 180.
- Do not simply return the country's capital coordinates.
- Ensure coordinates are geographically consistent with the predicted country and region.
- Do not claim coordinate precision that the image does not support.

CONFIDENCE:
- High: Multiple distinctive clues strongly support the prediction.
- Medium: Several clues support the prediction, but uncertainty remains.
- Low: Few reliable clues are visible or multiple locations remain plausible.

Return ONLY a valid JSON object in this exact format:

{
    "reason": "Brief explanation of visible clues",
    "alternative_countries": ["List of alternative countries considered"],
    "country": "Most likely country",
    "location": "Most likely city, region, or general area",
    "latitude": 0.0,
    "longitude": 0.0,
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
        max_completion_tokens=1000,
        reasoning_effort="medium"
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