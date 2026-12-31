"""Train the small Insu.AI model and report held-out validation loss."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from model import InsuLanguageModel
from tokenizer import CharTokenizer


@torch.no_grad()
def estimate_loss(model, train_ids, val_ids, block_size, batch_size, device, eval_batches):
    """Estimate loss on separate training and validation text."""
    model.eval()
    results = {}
    for name, source in (("train", train_ids), ("val", val_ids)):
        losses = []
        max_start = len(source) - block_size - 1
        if max_start < 0:
            raise SystemExit(f"{name} text is too short for block size {block_size}.")
        for _ in range(eval_batches):
            starts = torch.randint(0, max_start + 1, (batch_size,))
            x = torch.stack([source[s:s + block_size] for s in starts]).to(device)
            y = torch.stack([source[s + 1:s + block_size + 1] for s in starts]).to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Insu.AI experimental language model.")
    parser.add_argument("--data", default="dataset/training.txt")
    parser.add_argument("--validation-data", default="dataset/validation.txt")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.eval_interval, args.eval_batches) < 1 or args.block_size < 2:
        parser.error("steps, batch-size, eval-interval and eval-batches must be positive; block-size must be at least 2.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Training text not found: {data_path}")

    train_text = data_path.read_text(encoding="utf-8")
    val_path = Path(args.validation_data)
    if val_path.exists():
        val_text = val_path.read_text(encoding="utf-8")
        print(f"Using separate validation file: {val_path}")
    else:
        split_at = int(len(train_text) * 0.9)
        val_text = train_text[split_at:]
        train_text = train_text[:split_at]
        print("Warning: separate validation file not found; using the final 10% of training text.")

    if len(train_text) <= args.block_size + 1 or len(val_text) <= args.block_size + 1:
        raise SystemExit("Training and validation text must each be longer than block-size + 1.")

    # Build one shared vocabulary, but never train on the validation examples.
    tokenizer = CharTokenizer.from_text(train_text + val_text)
    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = InsuLanguageModel(tokenizer.vocab_size, block_size=args.block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def get_batch(source: torch.Tensor):
        max_start = len(source) - args.block_size - 1
        starts = torch.randint(0, max_start + 1, (args.batch_size,))
        x = torch.stack([source[s:s + args.block_size] for s in starts]).to(device)
        y = torch.stack([source[s + 1:s + args.block_size + 1] for s in starts]).to(device)
        return x, y

    model.train()
    for step in range(1, args.steps + 1):
        xb, yb = get_batch(train_ids)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(
                model, train_ids, val_ids, args.block_size,
                args.batch_size, device, args.eval_batches
            )
            print(
                f"step {step}/{args.steps} | "
                f"train loss {losses['train']:.4f} | val loss {losses['val']:.4f}"
            )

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
