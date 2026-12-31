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
    print("Note: quality depends entirely on the training text and training time.")
    while True:
        prompt = input("\nYou: ").strip()
        if prompt == "/exit":
            break
        if not prompt:
            continue
        try:
            encoded = tokenizer.encode(prompt)
        except ValueError as error:
            print(f"Insu.AI: {error}")
            continue
        context = torch.tensor([encoded], dtype=torch.long, device=device)
        with torch.no_grad():
            output = model.generate(context, max_new_tokens=180, temperature=0.8)
        generated = tokenizer.decode(output[0].tolist())
        print("Insu.AI:", generated[len(prompt):].strip())


if __name__ == "__main__":
    main()
