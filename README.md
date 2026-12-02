# Mini-LLM — train your own tiny chatbot from scratch

A single, self-contained Jupyter notebook ([`mini_llm_chat.ipynb`](mini_llm_chat.ipynb)) that builds a **small GPT-style language model end-to-end** and trains it to chat — so you can *see* the exact pipeline frontier LLMs (GPT, Claude, Llama…) are built with, just thousands of times smaller.

No downloads, no API keys, no GPU required. It trains on a few KB of built-in text on a laptop CPU in ~1–3 minutes.

---

## What's inside

| Stage | What it does |
|---|---|
| **1. Data** | A tiny built-in conversational corpus of `(user, assistant)` pairs, wrapped with `<\|user\|> … <\|bot\|> … <\|end\|>` markers so the model learns conversation *structure*. |
| **2. Tokenizer** | The simplest possible scheme — **one token per character**. Vocab = every distinct character in the text. |
| **3. Model** | A miniature **decoder-only Transformer** (`MiniGPT`): token + position embeddings → N transformer blocks (causal multi-head self-attention + MLP, residuals, pre-LayerNorm) → LM head. ~0.1–1M parameters. |
| **4. Training** | Next-token prediction with cross-entropy loss + AdamW + gradient clipping. The whole loop is ~10 lines. |
| **5. Inference** | Autoregressive sampling with temperature / top-k, plus a `respond()` helper and an interactive `chat()` loop. |
| **6. Reflection** | A table comparing this notebook to a frontier LLM — what actually changes at scale (spoiler: mostly *not* the architecture). |

---

## How it works

### The big picture

```mermaid
flowchart LR
    A["Chat pairs<br/>(user, bot)"] -->|wrap with<br/>special tokens| B["Structured text<br/>&lt;|user|&gt; … &lt;|bot|&gt; … &lt;|end|&gt;"]
    B -->|char tokenizer| C["Integer sequence"]
    C -->|"sample (x, y=x shifted by 1)"| D["MiniGPT<br/>decoder-only Transformer"]
    D -->|logits| E["Cross-entropy loss<br/>vs. next char"]
    E -->|backprop + AdamW| D
    D -.->|after training:<br/>autoregressive sampling| F["chat() / respond()"]
```

### Inside the model (one forward pass)

```mermaid
flowchart TB
    subgraph IN["Input"]
        tok["token ids (B, T)"]
    end
    tok --> te["Token embedding"]
    tok --> pe["Position embedding"]
    te --> add(("+"))
    pe --> add
    add --> blk

    subgraph blk["Transformer block ×N"]
        direction TB
        x0["x"] --> ln1["LayerNorm"]
        ln1 --> attn["Causal multi-head<br/>self-attention"]
        attn --> r1(("+ x"))
        x0 --> r1
        r1 --> ln2["LayerNorm"]
        ln2 --> mlp["MLP<br/>(Linear → GELU → Linear)"]
        mlp --> r2(("+"))
        r1 --> r2
    end

    blk --> lnf["Final LayerNorm"]
    lnf --> head["LM head (weight-tied)"]
    head --> logits["logits (B, T, vocab)"]
    logits -->|"softmax"| probs["P(next token)"]
```

**Causal self-attention** is the only place tokens talk to each other: each position computes queries/keys/values, scores every *earlier* position (`q·kᵀ / √d`, future positions masked to `-∞`), softmaxes the scores, and takes the weighted sum of values. Everything else (embeddings, MLP, LayerNorm, the LM head) operates on each position independently.

### Training loop

```mermaid
flowchart LR
    G["get_batch()<br/>random window of text"] --> M["model(x, y)"]
    M --> L["cross-entropy loss"]
    L --> BW["loss.backward()"]
    BW --> CL["clip grad norm"]
    CL --> ST["optimizer.step()"]
    ST -->|repeat max_iters| G
    M -.->|every eval_interval| EV["estimate_loss()<br/>train + val"]
```

That's the entire learning algorithm behind every LLM: show it text, ask it to predict the next token everywhere, measure the error, nudge every weight to reduce it.

### Generating a reply

To chat, the notebook exploits the structure it trained on — it feeds `<|user|> your message <|bot|>` and samples characters one at a time until the model emits `<|end|>`:

```mermaid
sequenceDiagram
    participant U as You
    participant R as respond()
    participant M as MiniGPT
    U->>R: "what is a transformer"
    R->>R: prompt = ⟨user⟩what is a transformer⟨bot⟩
    loop until ⟨end⟩ or max_new_tokens
        R->>M: forward(prompt + generated so far)
        M-->>R: logits → temperature → top-k → softmax → sample 1 char
    end
    R->>U: text between ⟨bot⟩ and ⟨end⟩
```

---

## Quick start

```bash
git clone https://github.com/awaisshah228/mini-llm.git
cd mini-llm
pip install jupyter        # if you don't have it
jupyter notebook mini_llm_chat.ipynb
```

Then **Run All**. The notebook installs `torch` and `matplotlib` itself on first run. After training finishes you'll get a loss curve, an automated demo, and an interactive chat cell.

Requirements: Python 3.9+ and ~the time it takes to make coffee. A GPU (CUDA) or Apple Silicon (MPS) is used automatically if available, but a CPU is fine.

---

## Knobs to turn

In the *Configure & instantiate* cell:

| Param | Default | Effect |
|---|---|---|
| `block_size` | 128 | Max context length, in characters |
| `n_layer` | 4 | Number of transformer blocks |
| `n_head` | 4 | Attention heads per block |
| `n_embd` | 128 | Embedding / hidden width |
| `max_iters` | 3000 | Training steps |
| `learning_rate` | 3e-4 | AdamW step size |

And the dataset itself lives in the `PAIRS` list — add your own `(question, answer)` pairs, re-run from Section 1, and watch the model learn them.

---

## How this differs from a frontier LLM

You run the *same* core recipe. The leap to ChatGPT / Claude / Gemini is mostly **scale plus a couple of extra stages**:

| | This notebook | Frontier LLM |
|---|---|---|
| Parameters | ~10⁵–10⁶ | ~10¹¹–10¹² |
| Training data | ~10⁴ characters | ~10¹³ tokens |
| Tokenizer | 1 char / token | BPE subwords (~100k vocab) |
| Hardware | your laptop CPU | thousands of GPUs/TPUs, weeks–months |
| Context window | 128 chars | 100k–1M+ tokens |
| Training stages | next-token prediction only | pretraining → supervised fine-tuning → RLHF / preference optimization |
| Extras | — | mixture-of-experts, flash-attention, RoPE, data curation, safety, evals… |

The architecture box (Section 3) barely changes. Everything *around* it does.

---

## Ideas to take it further

- Add your own `(user, bot)` pairs and re-train.
- Scale up `n_layer` / `n_embd` / `max_iters` on a GPU and compare loss curves.
- Swap in a public corpus (e.g. tiny-shakespeare) to see *pretraining* instead of *chat fine-tuning*.
- Replace the char tokenizer with a real BPE tokenizer (`tiktoken` / `tokenizers`).
- Implement a crude alignment pass: hand-write preferred vs. dispreferred replies and fine-tune on the preferred ones.

## Reading

- *Attention Is All You Need* — Vaswani et al., 2017
- Andrej Karpathy — *nanoGPT* and *"Let's build GPT"*
- The GPT-2 / GPT-3 papers

## License

MIT — do whatever you like.
