# Insu.AI

Insu.AI is a learning project to build a small language model from scratch using PyTorch. It does **not** call Gemini, Groq, OpenRouter, or another hosted language model.

## Current stage

- Character-level tokenizer
- Small decoder-only Transformer with causal self-attention
- Basic training loop
- Local text-generation script

This is an educational proof of concept. The starter dataset is deliberately tiny, so the model will produce weak and often nonsensical text. It is not a capable chatbot yet.

## Run

Use Python 3.10+ in an environment that can install PyTorch.

```bash
pip install -r requirements.txt
python train.py
python chat.py
```

You can provide a larger text file:

```bash
python train.py --data dataset/training.txt --steps 2000
```

Add text that you have permission to use. Keep the data UTF-8 encoded. The current character tokenizer only supports characters present in the training corpus; if a prompt contains a new character, add representative text and retrain.

## Project files

- `tokenizer.py` — character tokenizer
- `model.py` — causal Transformer
- `train.py` — training script
- `chat.py` — text generation
- `dataset/training.txt` — tiny starter corpus

## Important limitations

Training a useful general-purpose multilingual model requires a very large, carefully cleaned and legally usable dataset, extensive evaluation, and substantial GPU compute. A phone can edit the code and repository, but it is not a practical device for training a serious language model. This prototype is only the first engineering step.
