# GPT from scratch on Shakespeare

A self-learning project where I build a character-level language model in **PyTorch**, step by step, following Andrej Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY) tutorial. The model is trained on the *Tiny Shakespeare* dataset and generates Shakespeare-style text.

The goal was to understand how large language models work internally, so the code is heavily commented with my own explanations of each step.

> **Status:** learning project, work in progress. It is not original research.

## What the code covers

- **Data preparation:** reading the corpus, building a character-level vocabulary (65 characters), and encoding/decoding text to integers.
- **Train/validation split** (90/10) and random batch sampling with a context window (`block_size`).
- **Baseline language model:** token and position embeddings with a linear language-model head, trained with cross-entropy loss and the AdamW optimiser, with periodic train/validation loss evaluation.
- **Text generation:** sampling new characters from the softmax distribution.
- **The maths behind self-attention**, built up in four versions:
  1. averaging previous tokens with nested loops ("bag of words");
  2. the same with a lower-triangular weight matrix and matrix multiplication;
  3. the same with masking and softmax;
  4. a single **self-attention head** with keys, queries and values.

## How to run

```bash
pip install torch
python training.py
```

The script uses a GPU automatically if one is available (`cuda`), otherwise the CPU.

## Files

| File | Content |
| --- | --- |
| `training.py` | Data pipeline, model, training loop, generation and self-attention experiments |
| `input.txt` | Tiny Shakespeare corpus (from Karpathy's repository) |

## Next steps

- Turn the attention head into a module and combine several heads (multi-head attention).
- Add feed-forward layers, residual connections and layer normalisation to form full transformer blocks.
- Scale up the model and compare the validation loss with the baseline.

## Credits

Based on Andrej Karpathy's tutorial and his [nanoGPT](https://github.com/karpathy/nanoGPT) project. Written by Nil Mataró i Llobet.
