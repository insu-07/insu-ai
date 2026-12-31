"""Train the small Insu.AI model from scratch on a plain-text corpus."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from model import InsuLanguageModel
from tokenizer import CharTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Insu.AI experimental language model.")
    parser.add_argument("--data", default="dataset/training.txt")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.block_size < 2:
        parser.error("steps and batch-size must be positive; block-size must be at least 2.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset not found: {data_path}")

    text = data_path.read_text(encoding="utf-8")
    if len(text) <= args.block_size + 1:
        raise SystemExit(
            "Training text is too short. Add substantially more text to dataset/training.txt."
        )

    tokenizer = CharTokenizer.from_text(text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = max(args.block_size + 1, int(len(ids) * 0.9))
    train_ids = ids[:split]
    val_ids = ids[split:] if len(ids) - split > args.block_size else train_ids

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = InsuLanguageModel(tokenizer.vocab_size, block_size=args.block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def get_batch(source: torch.Tensor):
        max_start = len(source) - args.block_size - 1
        starts = torch.randint(0, max_start + 1, (args.batch_size,))
        x = torch.stack([source[s:s + args.block_size] for s in starts])
        y = torch.stack([source[s + 1:s + args.block_size + 1] for s in starts])
        return x.to(device), y.to(device)

    model.train()
    for step in range(1, args.steps + 1):
        xb, yb = get_batch(train_ids)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step {step}/{args.steps} | train loss {loss.item():.4f}")

    model.eval()
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(checkpoint_dir / "tokenizer.json")
    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
            "block_size": args.block_size,
            "n_embd": 128,
            "n_head": 4,
            "n_layer": 4,
        },
        checkpoint_dir / "insu_ai.pt",
    )
    print(f"Training finished on {device}. Checkpoint saved in {checkpoint_dir}/")


if __name__ == "__main__":
    main()
