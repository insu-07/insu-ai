"""Run text generation with a trained Insu.AI checkpoint."""
from pathlib import Path

import torch

from model import InsuLanguageModel
from tokenizer import CharTokenizer


def main() -> None:
    checkpoint_path = Path("checkpoints/insu_ai.pt")
    tokenizer_path = Path("checkpoints/tokenizer.json")
    if not checkpoint_path.exists() or not tokenizer_path.exists():
        raise SystemExit("Model files not found. Run python train.py first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    tokenizer = CharTokenizer.load(tokenizer_path)
    model = InsuLanguageModel(
        vocab_size=checkpoint["vocab_size"],
        block_size=checkpoint["block_size"],
        n_embd=checkpoint["n_embd"],
        n_head=checkpoint["n_head"],
        n_layer=checkpoint["n_layer"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print("Insu.AI experimental model. Type /exit to stop.")
    print("This is a small character-level model; replies may be inaccurate.")
    while True:
        user_text = input("\nYou: ").strip()
        if user_text == "/exit":
            break
        if not user_text:
            continue

        prompt = f"You: {user_text}\nInsu.AI:"
        try:
            encoded = tokenizer.encode(prompt)
        except ValueError as error:
            print(f"Insu.AI: {error}")
            continue

        # Keep only the most recent context if the prompt is longer than the model window.
        encoded = encoded[-checkpoint["block_size"]:]
        context = torch.tensor([encoded], dtype=torch.long, device=device)
        with torch.no_grad():
            output = model.generate(context, max_new_tokens=120, temperature=0.7)
        generated = tokenizer.decode(output[0].tolist())
        answer = generated[len(prompt):].split("\nYou:", 1)[0].strip()
        print("Insu.AI:", answer or "(No clear response generated.)")


if __name__ == "__main__":
    main()
