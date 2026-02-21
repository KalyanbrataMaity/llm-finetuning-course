import os
import sys 
import openai as OpenAI
import fire

def stream_base_model(
    model: str,
    prompt: str,
    api_url: str = None,
    api_key: str = None,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    stop_sequences: list = None
):
    # 1. Handle URl formatting
    # Huugingface Endpoints usually want the base url ending in /v1/
    url = api_url or os.getenv("HF_ENDPOINT_URL")
    key = api_key or os.getenv("HF_API_KEY")

    if not url or not key:
        raise ValueError("HF_ENDPOINT_URL and HF_API_KEY must be set")

    # Ensure URL ends with /v1/ for the OpenAI sdk
    if not url.endswith("/v1/"):
        url = url.rstrip("/") + "/v1/"
    
    client = OpenAI(api_key=key, base_url=url)

    if stop_sequences is None:
        stop_sequences = ["\n\n", "User"]

    try:
        # Using completions.create for Base models
        stream = client.completions.create(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop_sequences,
            stream=True
        )

        for chunk in stream:
            # For .completions, the text is in chunk.choices[0].text
            if chunk.choices[0] and chunk.choices[0].text:
                print(chunk.choices[0].text, end="", flush=True)

    except Exception as e:
        print(f"\n\n [Connection Error]: {e}")
        print(f"Attempted URL: {url}")

    
if __name__ == "__main__":
    fire.Fire(stream_base_model)