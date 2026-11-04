from ollama import Client

client = Client(host="http://localhost:11434")

try:
    print("Connecting to Ollama...")

    # Test whether Ollama is running
    models = client.list()
    print("Ollama connection successful!")

    # Test model availability
    model_name = "qwen3-vl:4b"

    available_models = [m.model for m in models.models]

    if not any(model_name in m for m in available_models):
        print(f"Model {model_name} is not downloaded.")
        print(f"Run: ollama pull {model_name}")
    else:
        print(f"Testing {model_name}...")

        response = client.chat(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": "Say 'Ollama is working' if you can read this."
                }
            ]
        )

        print("\nSUCCESS!")
        print(response.message.content)

except Exception as e:
    print("\nOllama test failed:")
    print(e)