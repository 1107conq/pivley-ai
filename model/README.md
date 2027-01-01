---
title: Pivley Model
emoji: 🟠
colorFrom: yellow
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Pivley's own model

A small GPT-style language model written from scratch in PyTorch: the transformer (`pivley/model.py`), a tokenizer trained on your data (`pivley/tokenizer.py`), the training loop (`train.py`) and a server (`server.py`) that the pivley.com website calls.

## What to expect

A model trained from scratch on free hardware will be far weaker than ChatGPT, Gemini or Claude. Those are thousands of times bigger and trained on thousands of times more text. With the settings below, Pivley will write fluent English and follow the shape of a conversation, but it will often get facts wrong, lose track of longer questions, and struggle with maths and code. Treat it as your own model to learn from and improve, not as a replacement for the big assistants yet.

Ways to make it better, roughly from least to most effort:

- **Train on more text, for longer.** Raise `--pretrain-tokens` and train over several sessions with `--resume`. This helps most.
- **Use a bigger preset.** `--preset base` (98M parameters) is noticeably better than `small`, but needs about three times the GPU time.
- **Choose your own data.** Pass any Hugging Face dataset or your own `.txt` or `.jsonl` files to `prepare.py`. Chat data in your own style and on your own topics shapes how Pivley answers.
- **Fine-tune an existing open model instead.** Starting from a model that someone else has already pretrained, such as a small Llama, Qwen or SmolLM model, gives much better answers for the same GPU time. It is no longer "from scratch", but the server and website would work the same way.

## The three steps

Training needs a GPU. Two notebooks run every step on a free one:

- **Google Colab**: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/1107conq/pivley-ai/blob/main/model/train_on_colab.ipynb). Works with any Google account. Progress is saved to your Google Drive, so after a disconnect you run it again and it carries on.
- **Kaggle**: `train_on_kaggle.ipynb`. Kaggle gives about 30 GPU hours a week, but new accounts have to wait before they can run notebooks.

To run the steps yourself:

```bash
pip install -r requirements.txt
huggingface-cli login            # or set HF_TOKEN; downloads are slow without it

# 1. Download text, train the tokenizer, and turn the text into token files.
python prepare.py

# 2. Learn language from general text, then learn to chat.
python train.py --data data/pretrain --out runs/pretrain --preset small
python train.py --data data/chat --out runs/chat --init-from runs/pretrain/model --lr 1e-4

# Try it in the terminal.
python chat.py runs/chat/model

# 3. Put it online (see below).
HF_TOKEN=... PIVLEY_API_KEY=... python deploy.py runs/chat/model
```

The training log prints the loss, speed and time left. If a session stops early, run the same command again with `--resume`.

By default, pretraining reads 700 million tokens of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), a collection of educational web pages, and chat training uses [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), a set of example conversations. For a quick test that finishes in minutes, even on a laptop:

```bash
python prepare.py --out data-test --vocab-size 8192 --tokenizer-docs 5K --pretrain-tokens 6M --chat-tokens 3M
python train.py --data data-test/pretrain --out runs-test/pretrain --preset tiny --batch-size 16 --grad-accum 1 --lr 2e-3
python train.py --data data-test/chat --out runs-test/chat --init-from runs-test/pretrain/model --batch-size 16 --grad-accum 1 --lr 5e-4
```

### Using your own data

```bash
python prepare.py --pretrain-source my-books.txt      # documents separated by blank lines
python prepare.py --only chat --chat-source my-chats.jsonl
```

Each line of a chat `.jsonl` file holds one conversation:

```json
{"messages": [{"role": "user", "content": "Hi!"}, {"role": "assistant", "content": "Hello! What can I do for you?"}]}
```

Only the assistant's replies are learned. System messages are ignored, because a model this small can't follow them reliably.

## Putting it online

Vercel can't run PyTorch, so the model runs on a free [Hugging Face Space](https://huggingface.co/docs/hub/spaces-overview), which gives 2 CPU cores and 16 GB of memory at no cost. The website sends each chat message to it.

1. Make a Hugging Face account and an access token with **write** permission (Settings > Access Tokens).
2. Make up a long random password for the model server. This stops other people from using it directly.
3. Run `deploy.py` with both, as shown above. It uploads the model to a private repository and the server to a Space, and prints the two settings for Vercel.
4. In Vercel, add `PIVLEY_MODEL_URL` and `PIVLEY_API_KEY` under Settings > Environment Variables, then redeploy. When `PIVLEY_MODEL_URL` is set, the website uses Pivley's model instead of Claude.

A free Space goes to sleep when nobody has used it for a while. The first message after that waits while it wakes up, which can take a minute or more. A small model answers at a usable speed on the free CPU, but one person's reply waits for another's to finish.

## The model

| Preset | Parameters | Layers | Width | Context |
| --- | --- | --- | --- | --- |
| `tiny` | 3M | 4 | 128 | 256 tokens |
| `small` | 34M | 8 | 512 | 1,024 tokens |
| `base` | 98M | 12 | 768 | 1,024 tokens |

It is a decoder-only transformer with rotary position embeddings, RMSNorm, a SwiGLU feed-forward layer and tied embeddings, trained with AdamW and a cosine learning rate schedule. The tokenizer is byte-level BPE, so it can write any text, including emoji and other languages, though it learns best whatever it sees most in training.

`python -m pytest tests` runs the tests.
