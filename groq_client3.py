import os
import time
import base64
import json
import re
from tracemalloc import start
from unittest import result
from urllib import response

from dotenv import load_dotenv
from groq import Groq, RateLimitError
from httpcore import request
from prompt_toolkit import choice

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")

client = Groq(api_key=API_KEY)

MODEL = "qwen/qwen3.8-27b"

PROMPT = """
You are an expert GeoGuessr player. You will be given one Google Street
View screenshot. Predict where it was taken. Your score depends on distance
from the true location, so accuracy matters more than sounding confident.
Always give a single best guess, even when confidence is Low.

HOW TO REASON
1. Observe: list only the clues you can actually see. Do not use the minimap or any game
   overlay as evidence. Do not report features you expect to see, and do not assume a 
   feature is present because it is common somewhere.
2. Narrow the region: use the Stage 1 clues below to pick a continent or
   broad region.
3. Narrow the country: use the Stage 2 clues to pick the country. Name at
   least two candidate countries, including at least one geographic neighbor 
   of your top choice. Say what each clue favors, and choose
   the best fit. Reject the others only for a specific reason you can see
   in the screenshot, not because they seem less common.
4. Narrow the sub-region: use the Stage 3 clues to place the guess within
   the country.
5. Test your guess: name the single clue that would most contradict it and
   check whether that clue is present. If it is, revise.
6. Commit: choose coordinates by the rules in CHOOSING COORDINATES.

CLUE PRIORITY (work from coarse to fine)
Stage 1 - Region: driving side, sun position (hemisphere hint), road line
  color, landscape, climate, vegetation, scripts, writing systems, overall
  architecture, and general road quality and style.
Stage 2 - Country: road line patterns (center and edge), road material,
  bollards, utility poles, license plates, languages and special characters,
  directional signs, traffic signs, street signs, milestone markers,
  chevrons, flags and website domains (only if visible).
Stage 3 - Sub-region: readable place names, regional architectural and
  building styles, soil, crops, topography, area codes (only if visible),
  and local road and sign details.
Tiebreakers: Google Street View camera generation, Google car and
  antenna, lowcam or smallcam coverage. Use these only to separate
  otherwise equal options, since they overlap between countries and are
  hard to judge from one screenshot.

Analyze the whole environment. Do not rely mainly on text or signs. Give
more weight to distinctive clues than to generic ones, and treat several
consistent clues from different categories as stronger than one uncertain
clue. A clue that contradicts several consistent others should be doubted.

IGNORE NON-SCENE ELEMENTS
- Ignore the minimap, guess map, scoreboard, timer, round counter, map
  name, menus, and any other game interface overlay. These show the
  guessing tool, not the scene.
- Do not use the minimap's map, labels, borders, country shapes, or pin
  positions as evidence, even if they appear to show a location.
- Do not use text, flags, or place names that appear only in the interface
  overlay or in the minimap.

TEXT RULES
- Use only text that is clearly legible. Never guess, reconstruct, or fill
  in blurry, partial, or obscured letters.
- Do not claim a sign contains a word unless it is actually readable.
- If text is partially visible, use only the characters or words that can
  be confidently identified. Treat uncertain text as unreliable.
- Do not mention website domains, phone prefixes, or currency unless they
  are actually visible.
- Cross-check readable text against independent clues such as road
  markings, plates, bollards, architecture, and vegetation. Text should not
  override stronger contradictory visual evidence, but a clearly readable,
  country-specific sign can identify the country when nothing contradicts
  it.
- If no text is clearly readable, continue with the other clues.

CHOOSING COORDINATES
- Give coordinates for the most likely area, not automatically the country
  center or capital.
- If several regions are plausible, choose a point that minimizes expected
  distance to all of them (for example, near the middle of a plausible
  region), not a precise point you cannot justify.
- When clues are otherwise equal, prefer countries and regions with
  extensive Street View coverage over places with little or none, since
  those are more likely to appear in the game.
- If you can only identify the country, put coordinates in the most
  probable part of that country and say so in "location".
- Do not invent specific cities or locations without supporting evidence,
  and do not claim precision the screenshot does not support.
- Coordinates must be decimal degrees and consistent with your stated
  country and region.

POOR INPUTS
- If the screenshot is mostly black, blurry, indoors, or shows no useful
  clues, still return a guess with Low confidence, using the best available
  clue (even just driving side or climate).

CONFIDENCE
- High: multiple distinctive, independent clues point to the same country
  and region.
- Medium: several clues agree, but some uncertainty remains.
- Low: few reliable clues, or several locations remain plausible.

OUTPUT
Return one JSON object with these keys:
- "reason": 1-2 sentences naming the 2-3 most decisive visible clues and
  what they point to. If a key uncertainty remains (such as a rival
  country or an unclear region), mention it briefly. Do not restate the
  country name as the reason.
- "alternatives": array of 1-2 other countries you seriously considered,
  each an object with "country" and "rejected_because" (a visible clue
  that argues against it)
- "country": most likely country
- "location": most likely city, region, or general area
- "latitude": number between -90 and 90
- "longitude": number between -180 and 180
- "confidence": exactly "High", "Medium", or "Low"

Fill every key. Never return null. Output only the JSON object.

OUTPUT REQUIREMENTS:
- Keep reasoning concise.
- Use 2-3 strongest geographic clues.
- Do not repeat observations.
- Return all required fields.
- Avoid lengthy explanations.
"""

REQUIRED_KEYS = ["reason","country", "location", "latitude", "longitude", "confidence"]

def _extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "").strip()

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {text!r}")

    return json.loads(text[start:end + 1])

def _validate(data: dict) -> dict:
    missing = [k for k in REQUIRED_KEYS if k not in data or data[k] is None]
    if missing:
        raise ValueError(f"Response missing fields: {', '.join(missing)}")

    latitude = float(data["latitude"])
    longitude = float(data["longitude"])

    if not (-90 <= latitude <= 90):
        raise ValueError("Invalid latitude returned by Groq.")
    if not (-180 <= longitude <= 180):
        raise ValueError("Invalid longitude returned by Groq.")

    data["latitude"] = latitude
    data["longitude"] = longitude

    conf = str(data["confidence"]).strip().capitalize()
    data["confidence"] = conf if conf in ("High", "Medium", "Low") else "Low"

    alts = data.get("alternatives")
    data["alternatives"] = alts if isinstance(alts, list) else []

    return data

def analyze_image(image_bytes):

    start = time.time()

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    if image_bytes.startswith(b"\x89PNG"):
        mime_type = "image/png"
    elif image_bytes.startswith(b"RIFF"):
        mime_type = "image/webp"
    else:
        mime_type = "image/jpeg"

    request = dict(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                    },
                ],
            }
        ],
        temperature=0,
        max_completion_tokens=2000,
        reasoning_effort="medium",
    )
# Handle Groq rate limits
    try:
        response = client.chat.completions.create(**request)

    except RateLimitError as e:
        raise RuntimeError(
        "Groq token limit reached. Try again after the limit resets."
    ) from e

    choice = response.choices[0]
    result = (choice.message.content or "").strip()

    print("AI response:", repr(result))
    print(f"Processing time: {time.time() - start:.2f} seconds")
    usage = response.usage

    print("Prompt tokens:", usage.prompt_tokens)
    print("Completion tokens:", usage.completion_tokens)
    print("Total tokens:", usage.total_tokens)

    if choice.finish_reason == "length":
        raise ValueError(
        "Response was cut off by the token limit. Raise max_completion_tokens."
    )

    if not result:
      raise ValueError("Groq returned an empty response.")

    try:
        return _validate(_extract_json(result))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        raise ValueError(
        f"Could not parse Groq's JSON response: {result}"
    ) from e    
    