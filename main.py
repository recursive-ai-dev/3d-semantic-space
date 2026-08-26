import json
from semantic_engine import SemanticEngine

def main():
    engine = SemanticEngine()

    prompts = [
        "Will the bank transfer my money tomorrow?",
        "The quick brown fox jumped over the lazy dog.",
        "The system has been compromised."
    ]

    for prompt in prompts:
        print(f"\n--- Prompt: '{prompt}' ---")
        result = engine.process_prompt(prompt)
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
