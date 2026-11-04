import os
import time
import base64
import re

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

Analyze this GeoGuessr screenshot and identify the most likely country.

Consider any useful geographic clues visible in the image, including:
- Language, writing systems, alphabets and recognizable characters
- Driving side (left or right)
- Flags and website domains
- Vehicle registration plates
- Road markings
- Street signs
- Traffic and directional signs
- Bollards
- Utility poles
- Landscape and terrain
- Vegetation and crops
- Architecture and buildings
- Geological features and topography
- Google Street View coverage and known GeoGuessr locations and coverage

TEXT AND SIGN ANALYSIS:
- Only interpret text that is clearly legible in the screenshot.
- Never guess, reconstruct, or fill in missing or blurry letters.
- Do not claim a sign contains a particular word unless you can actually read it.
- If text is partially visible, use only the characters you can confidently identify.
- Treat uncertain text as unreliable evidence and do not use it to determine the country.
- Never let a single sign or text interpretation determine the country by itself.
- Verify text-based clues against other visible geographic features.
- Do not assume a sign's language or meaning based on its appearance alone.

REASONING GUIDELINES:
- Base your prediction on evidence actually visible in the screenshot.
- Do not invent or assume visual details.
- Consider multiple clues together rather than relying on one uncertain detail.
- Give more weight to distinctive and reliable clues than ambiguous ones.
- Evaluate the overall scene rather than focusing disproportionately on one object or clue.
- Consider the landscape, road infrastructure, architecture, and other environmental details alongside signs and text.
- Distinguish between clues that strongly indicate a country and clues shared by multiple countries.
- Explain the specific clues that influenced your decision.
- If the evidence is inconclusive, acknowledge the uncertainty rather than forcing a confident prediction.

Respond using this format:

COUNTRY: [Most likely country]

REASON: [Brief explanation of the actual visible clues supporting your prediction]

CONFIDENCE: [High, Medium, or Low]
"""

def analyze_image(image_bytes):

    start = time.time()

    # Convert image bytes to base64
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    # Detect image format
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
        max_completion_tokens=150,
        reasoning_effort="none"
    )

    print("Full Groq response:", response)

    result = response.choices[0].message.content.strip()

    print("AI response:", repr(result))
    print(f"Processing time: {time.time() - start:.2f} seconds")

    if not result:
        raise ValueError(
            "Groq returned an empty response."
        )

    return {"country": result}
