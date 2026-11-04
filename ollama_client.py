import ollama
import time

MODEL = "qwen3-vl:4b"

PROMPT = """
Look at this GeoGuessr screenshot.
Identify the most likely country.
Respond with ONLY the country name.
"""

def analyze_image(image_bytes):

    start = time.time()

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": PROMPT,
                "images": [image_bytes]
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 150
        },
        keep_alive="30m"
    )

    print("Full Ollama response:", response)
    print("Message:", response.message)

    result = response.message.content.strip()

    print("AI response:", repr(result))
    print(f"Processing time: {time.time() - start:.2f} seconds")

    if not result:
        raise ValueError(
            "Ollama returned an empty response. Check the full response printed above."
        )

    return {"country": result}
