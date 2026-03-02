# 🎯 Fine-Tuning LLMs: A Beginner's Complete Roadmap

> **For:** Someone who understands core ML/DL, Transformers, and Language Modeling fundamentals, but has zero fine-tuning experience.
>
> **Hardware:** M1 MacBook Air (8GB/16GB unified memory) + Google Colab free tier (T4 GPU)

---

## Table of Contents

1. [Brutal Honesty First: What You Need to Know](#1-brutal-honesty-first)
2. [What IS Fine-Tuning, Really?](#2-what-is-fine-tuning-really)
3. [The Full Landscape of Fine-Tuning Techniques](#3-the-full-landscape-of-fine-tuning-techniques)
4. [Which Technique Should YOU Use?](#4-which-technique-should-you-use)
5. [Your Hardware Situation: M1 Mac vs Colab T4](#5-your-hardware-situation)
6. [Unsloth — What It Is and Why Your Friend Is Right](#6-unsloth)
7. [Step-by-Step Learning Roadmap](#7-step-by-step-learning-roadmap)
8. [Project 1: The Fundamentals Builder](#8-project-1-the-fundamentals-builder)
9. [Project 2: The Resume-Worthy Project](#9-project-2-the-resume-worthy-project)
10. [Recommended Resources](#10-recommended-resources)

---

## 1. Brutal Honesty First

Let me be upfront about a few things before we dive in:

### ⚠️ Your M1 Mac Air is NOT Your Fine-Tuning Machine

- **M1 Mac Air has 8GB or 16GB unified memory** (GPU + CPU share the same RAM). Fine-tuning even a 7B parameter model in full precision needs ~84GB. Even with QLoRA, a 7B model needs ~6-8GB of VRAM *just for the model weights*, leaving very little headroom for gradients, optimizer states, and activations.
- **You CAN do small experiments locally** using Apple's MLX framework with LoRA/QLoRA on models ≤3B parameters, but it will be **slow** and limited.
- **Your primary fine-tuning will happen on Google Colab with a T4 GPU.** This is not a limitation—this is the standard path most people take.
- Apple's MLX framework is maturing, but it's nowhere near the ecosystem maturity of PyTorch + CUDA. Most tutorials, libraries, and tooling assume NVIDIA GPUs.

### ⚠️ Google Colab Free Tier Has Real Constraints

| Resource | Free Tier Allocation |
|---|---|
| GPU | T4 (15GB VRAM) — *not guaranteed, sometimes you get a K80* |
| System RAM | ~12GB |
| Disk | ~100GB temporary |
| Session Duration | Max ~12 hours, idle timeout ~90 min |
| Stability | Sessions can be preempted (killed) without warning |

**Bottom line:** You can fine-tune models up to ~7B parameters with QLoRA on the T4. You cannot do full fine-tuning of anything meaningful. This is fine—QLoRA is what the industry uses anyway.

### ⚠️ Fine-Tuning ≠ Training from Scratch

You already know this given your background, but it's worth being explicit: fine-tuning takes an already pre-trained model and adapts it to a specific task or domain. You're NOT creating a new model. You're specializing an existing one.

---

## 2. What IS Fine-Tuning, Really?

Since you understand Transformers and Language Modeling, here's the precise picture:

### The Spectrum of Adaptation

```
Prompting → Few-Shot → Prompt Tuning → Fine-Tuning (PEFT) → Full Fine-Tuning → Pre-Training
   ↑                                                                                    ↑
 Zero cost,                                                                     Enormous cost,
 least control                                                                  most control
```

**Fine-tuning** is taking a pre-trained model's weights and updating *some or all* of them on your task-specific dataset using backpropagation. There are two broad flavors:

1. **Full Fine-Tuning**: Update ALL parameters. Requires enormous compute. For a 7B model: ~84GB GPU memory. Rarely needed.
2. **Parameter-Efficient Fine-Tuning (PEFT)**: Freeze most parameters, train only a tiny subset (~0.1-2% of total). Achieves 95-98% of full fine-tuning performance at a fraction of the cost.

### When Should You Fine-Tune vs. Just Prompt?

| Scenario | Approach |
|---|---|
| General Q&A, simple tasks | Prompting + RAG |
| Consistent output format/style | Fine-tuning |
| Domain-specific knowledge (medical, legal, code) | Fine-tuning |
| Teaching the model a new behavior or "personality" | Fine-tuning |
| Reducing hallucinations for a narrow domain | Fine-tuning + RAG |

---

## 3. The Full Landscape of Fine-Tuning Techniques

Here's the **complete picture**, not just the 3 you've heard of. I'm grouping them logically:

### 3A. Parameter-Efficient Fine-Tuning (PEFT) Methods

PEFT is not a single technique—it's a **family** of techniques. Here are the important ones:

#### The Core Techniques (You Must Know These)

| Technique | What It Does | Trainable Params | Memory | Key Idea |
|---|---|---|---|---|
| **LoRA** | Injects low-rank matrices (A, B) into attention layers | ~0.1-1% | Moderate | Weight update ΔW ≈ A × B where A,B are small matrices |
| **QLoRA** | LoRA + 4-bit quantized base model | ~0.1-1% | Very Low | Base model in 4-bit, compute in 16-bit, LoRA adapters in FP16 |
| **DoRA** | LoRA + weight decomposition into magnitude and direction | ~0.1-1% | Moderate | Decomposes updates into magnitude and direction components; closer to full fine-tuning performance |

#### Other Techniques (Good to Know, Not Essential for You Right Now)

| Technique | What It Does | When to Use |
|---|---|---|
| **Adapter Tuning** | Inserts small neural network "adapter" modules between transformer layers | Historically important, largely superseded by LoRA |
| **Prefix Tuning** | Prepends trainable "virtual tokens" to the input at every layer | Good for text generation tasks |
| **Prompt Tuning** | Learns continuous "soft prompt" embeddings prepended to input | Very lightweight, but limited expressiveness |
| **IA³** | Learns scaling vectors for keys, values, and FFN activations | Extremely few parameters, fast to train |
| **AdaLoRA** | LoRA but adaptively allocates rank across layers based on importance | When you want automatic rank selection |
| **VeRA** | Uses shared frozen random matrices + layer-specific scaling vectors | Extreme parameter reduction |

#### Bleeding Edge (For Your Awareness)

- **GRPO (Generalized Reinforcement Learning Policy Optimization)**: For training reasoning models à la DeepSeek-R1. Unsloth supports this.
- **DPO (Direct Preference Optimization)**: An alternative to RLHF for alignment.
- **ORPO**: Combines SFT and preference alignment in one step.

### 3B. The Fine-Tuning "Pipeline" Methods

These aren't PEFT techniques per se but are *stages* in the fine-tuning pipeline:

1. **Supervised Fine-Tuning (SFT)**: Train on (instruction, response) pairs. This is the bread-and-butter—what you'll do in your projects.
2. **RLHF (Reinforcement Learning from Human Feedback)**: Use human preferences to train a reward model, then use RL to optimize the LLM. Complex, expensive. Used by OpenAI, Anthropic.
3. **DPO/ORPO/GRPO**: Simpler alternatives to RLHF that skip the reward model.

### 3C. Hierarchy of Understanding

```
You need to deeply understand:
├── LoRA (HOW and WHY it works)
├── QLoRA (the quantization layer on top)
└── SFT (the training paradigm)

Nice to understand conceptually:
├── DoRA, AdaLoRA
├── DPO
└── Prefix/Prompt Tuning

Can skip for now:
├── RLHF (too complex, too expensive)
├── Adapter Tuning (mostly historical)
└── VeRA, IA³ (niche)
```

---

## 4. Which Technique Should YOU Use?

**Short answer: QLoRA with SFT. Period.**

Here's why:

| Factor | Your Situation | Best Technique |
|---|---|---|
| Hardware | T4 GPU (15GB VRAM) | QLoRA (4-bit base model fits in ~4-5GB for 7B) |
| Experience | Beginner | QLoRA (simplest practical setup with Unsloth) |
| Cost | Free (Colab) | QLoRA (most memory-efficient) |
| Performance | Learning, not production | QLoRA (95%+ of full fine-tuning quality) |
| Ecosystem | Best tutorials/tooling | QLoRA (most popular, best documented) |

**LoRA without quantization** is fine too, but on a T4, you'll be limited to smaller models (~3B). With QLoRA you can go up to 7-8B, which gives you access to much more capable base models.

---

## 5. Your Hardware Situation

### M1 Mac Air — What It's Good For

| Use Case | Feasibility |
|---|---|
| **Running inference** on quantized models (GGUF via Ollama/llama.cpp) | ✅ Great |
| **Fine-tuning ≤3B models** with MLX + LoRA | ⚠️ Possible but slow |
| **Data preparation and dataset creation** | ✅ Perfect |
| **Writing and testing training scripts** (syntax, logic check) | ✅ Perfect |
| **Fine-tuning 7B+ models** | ❌ Not practical |
| **Full fine-tuning of anything** | ❌ No |

**My recommendation:** Use your Mac for:
1. Data prep (cleaning, formatting datasets into JSONL/Alpaca format)
2. Running inference on your fine-tuned models (download from Hugging Face after training)
3. Small-scale experiments with MLX if you want to explore the Apple ecosystem
4. Writing and debugging code before running on Colab

### Google Colab T4 — Your Main Training Environment

The T4 GPU has:
- **15GB VRAM** (enough for QLoRA on 7B models)
- **FP16 and INT8 support** (hardware accelerated)
- **Tensor Cores** (speed up mixed-precision training)

**What you can fine-tune on a T4:**

| Model Size | Full Fine-Tuning | LoRA (16-bit) | QLoRA (4-bit) |
|---|---|---|---|
| 1-3B (Phi-3 Mini, Llama 3.2 1B/3B) | ❌ | ✅ | ✅ |
| 7-8B (Llama 3.1 8B, Mistral 7B, Gemma 7B) | ❌ | ⚠️ Tight | ✅ |
| 13B+ | ❌ | ❌ | ❌ |

---

## 6. Unsloth

### What Is Unsloth?

Unsloth is an **open-source optimization library** that makes fine-tuning LLMs significantly faster and more memory-efficient. It's NOT an alternative to LoRA/QLoRA—it **wraps around** them and makes them run better.

Think of it like this:
```
Without Unsloth:  HuggingFace Transformers + PEFT + TRL → Training
With Unsloth:     Unsloth (optimized Transformers + PEFT + TRL) → Training (2x faster, 60% less VRAM)
```

### How Does Unsloth Achieve This?

1. **Manual backpropagation derivations** — Instead of relying on PyTorch autograd, they hand-derive and optimize the backward pass
2. **Custom Triton kernels** — Custom GPU kernels written in OpenAI's Triton language, bypassing slower generic implementations
3. **Dynamic 4-bit quantization** — Smarter quantization that adapts to the computation
4. **Fused operations** — Merge multiple GPU operations to reduce memory overhead

### Why Your Friend Is Right

Your friend's advice is solid. Here's why:

| Vanilla Training Stack | With Unsloth |
|---|---|
| 7B model QLoRA: ~12GB VRAM | 7B model QLoRA: ~5-6GB VRAM |
| Training time: X hours | Training time: X/2 hours |
| Colab might time out | Fits well within session limits |
| Requires careful memory management | "Just works" in most cases |

### Unsloth Free vs Pro

| Feature | Free (Open Source) | Pro |
|---|---|---|
| Speed | 2x faster than vanilla HF | Up to 32x faster |
| VRAM savings | 60% less | Up to 90% less |
| Multi-GPU | Single GPU only | Yes |
| Price | Free | Paid |

**For your use case, the free tier is more than sufficient.**

### What Unsloth Supports (as of early 2025)

- **Models**: Llama 1/2/3/3.1/3.2/3.3, Mistral, Gemma, Qwen, Phi-3/3.5, DeepSeek-R1, and many more
- **Techniques**: LoRA, QLoRA, SFT, DPO, GRPO
- **Export**: GGUF (for llama.cpp/Ollama), VLLM, HuggingFace format
- **Platform**: Google Colab, Kaggle, local NVIDIA GPU

### ⚠️ Unsloth Limitation for You

Unsloth requires NVIDIA CUDA GPUs. **It does NOT work on your M1 Mac.** This is not a deal-breaker—you'll use it on Colab. But be aware that Unsloth code you write on Colab won't run locally on your Mac.

---

## 7. Step-by-Step Learning Roadmap

### Phase 1: Conceptual Foundation (2-3 days)

> **Goal:** Deeply understand WHAT you're doing before you touch code.

- [ ] **Read the LoRA paper abstract + Section 1-3** — [ArXiv: LoRA](https://arxiv.org/abs/2106.09685). You don't need to understand every math detail, but grasp the key insight: weight updates can be decomposed into low-rank matrices.
- [ ] **Read the QLoRA paper abstract + Section 1-2** — [ArXiv: QLoRA](https://arxiv.org/abs/2305.14314). Key insight: you can quantize the base model to 4-bit and apply LoRA on top without significant quality loss.
- [ ] **Understand the key hyperparameters** of LoRA:
  - `r` (rank): controls the capacity of the adapter. Higher = more expressive but more parameters. Start with 8-32.
  - `lora_alpha`: scaling factor. Typically set to 2× the rank.
  - `lora_dropout`: regularization. 0.05-0.1 is common.
  - `target_modules`: which layers to apply LoRA to (attention projections: q_proj, k_proj, v_proj, o_proj).
- [ ] **Understand the dataset format** for SFT:
  - **Alpaca format**: `{"instruction": "...", "input": "...", "output": "..."}`
  - **ChatML/Conversational format**: `[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]`
  - **ShareGPT format**: Similar to ChatML but with "human"/"gpt" roles.
- [ ] **Understand quantization basics**: What 4-bit and 8-bit quantization means, what `bitsandbytes` does, what NF4 (Normal Float 4) is.

### Phase 2: Hands-On "Hello World" (2-3 days)

> **Goal:** Get your first fine-tuning run working end-to-end on Colab.

- [ ] **Set up a Google Colab notebook** with T4 GPU
- [ ] **Install the stack**: `unsloth`, `transformers`, `peft`, `trl`, `datasets`, `bitsandbytes`
- [ ] **Follow the official Unsloth starter notebook** — Unsloth maintains Google Colab notebooks on their [GitHub](https://github.com/unslothai/unsloth) and [docs](https://docs.unsloth.ai/). Start with their Llama or Mistral notebook.
- [ ] **Fine-tune a small model** (Llama 3.2 1B or similar) on the **Alpaca dataset** (52K instruction-following examples). This is the "Hello World" of fine-tuning.
- [ ] **Observe the training process**: Watch the loss curve, understand what's happening at each step.
- [ ] **Test your fine-tuned model**: Give it prompts and compare responses before vs after fine-tuning.
- [ ] **Save and export the model**: Learn to save LoRA adapters and merge them with the base model.

### Phase 3: Deepening Understanding (3-4 days)

> **Goal:** Understand the knobs and levers so you can make informed choices.

- [ ] **Experiment with hyperparameters**: Try different values of `r`, `lora_alpha`, learning rate, batch size. Observe how they affect loss and output quality.
- [ ] **Try different base models**: Compare fine-tuning Llama 3.2 1B vs 3B vs Mistral 7B on the same dataset. Compare output quality.
- [ ] **Understand evaluation**: How do you measure if your fine-tuning actually helped? Learn about perplexity, BLEU, ROUGE, and qualitative evaluation.
- [ ] **Learn dataset preparation**: Create a small custom dataset (10-50 examples) in Alpaca format and fine-tune on it. See how even small datasets can shift model behavior.
- [ ] **Understand model merging**: Learn how LoRA adapters can be merged back into the base model vs kept separate.

### Phase 4: Project 1 — The Fundamentals Builder (1 week)

> See [Section 8](#8-project-1-the-fundamentals-builder) for full details.

### Phase 5: Project 2 — The Resume Project (1-2 weeks)

> See [Section 9](#9-project-2-the-resume-worthy-project) for full details.

### Phase 6 (Optional): Advanced Exploration

- [ ] Try DPO alignment training
- [ ] Explore GRPO for reasoning with Unsloth
- [ ] Experiment with MLX fine-tuning on your M1 Mac
- [ ] Try multi-task fine-tuning
- [ ] Fine-tune a vision-language model (multimodal)

---

## 8. Project 1: The Fundamentals Builder

### 🎓 "Fine-Tune a 7B Model to Be a Domain-Specific Q&A Assistant"

**Objective:** Fine-tune Mistral 7B or Llama 3.1 8B using QLoRA + SFT to act as a specialized Q&A assistant for a specific domain.

**Suggested Domain: Python Programming Q&A**

**Why this project:**
- Forces you to learn the entire pipeline end-to-end
- Dataset is readily available and clean
- Easy to evaluate (you can judge if Python answers are correct)
- Not so trivial that you learn nothing

### Dataset

**Use: [`sahil2801/CodeAlpaca-20k`](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k)**
- ~20K instruction-response pairs for code generation
- Clean, well-formatted in Alpaca format
- Small enough to train quickly on a T4 (~30-60 min with Unsloth)

### What You'll Learn

| Skill | How This Project Teaches It |
|---|---|
| Dataset loading & formatting | Loading from HuggingFace Hub, converting to chat template |
| QLoRA configuration | Setting up BitsAndBytesConfig, LoraConfig |
| Training with SFTTrainer | Configuring training arguments, monitoring loss |
| Model evaluation | Comparing base vs fine-tuned outputs on Python questions |
| Model saving & export | Saving adapters, merging, exporting to GGUF for local use |
| Inference | Running the fine-tuned model and testing it |

### Step-by-Step Implementation Outline

1. Set up Colab notebook with T4 GPU
2. Install Unsloth + dependencies
3. Load base model (Llama 3.1 8B) in 4-bit with Unsloth
4. Load and format the CodeAlpaca-20k dataset
5. Apply LoRA with `r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`
6. Configure SFTTrainer (lr=2e-4, batch_size=4, gradient_accumulation=4, epochs=1-3)
7. Train (~30-60 min)
8. Evaluate: test on 10-20 Python questions, compare base vs fine-tuned
9. Save LoRA adapters to HuggingFace Hub
10. Export to GGUF, download to Mac, run with Ollama

### Deliverables

- [ ] Working Colab notebook with full pipeline
- [ ] Before/after comparison of model outputs
- [ ] LoRA adapter published on HuggingFace Hub
- [ ] Model running locally on your Mac via Ollama

---

## 9. Project 2: The Resume-Worthy Project

### 🏆 "Fine-Tune a Reasoning Model on Indian Legal Case Judgment Prediction"

**Objective:** Fine-tune Llama 3.1 8B or Mistral 7B to predict the outcome of Indian legal cases and provide reasoning for the judgment, using real Supreme Court data.

### Why This is Resume-Worthy

1. **Unique domain** — Indian legal NLP is an underexplored area; most people fine-tune on generic English datasets
2. **Real-world data** — Uses actual Supreme Court of India case data
3. **Challenging task** — Requires the model to reason about facts and law, not just pattern match
4. **Demonstrable impact** — Legal AI is a massive, growing field
5. **Shows depth** — Involves custom dataset curation, evaluation design, and domain adaptation
6. **Conversation starter** — Interviewers will ask about this because it's genuinely interesting

### Dataset

**Use: [`nickrosh/Evol-Instruct-Code-80k-v1`](https://huggingface.co/datasets/nickrosh/Evol-Instruct-Code-80k-v1) is NOT what we want. Instead:**

**Primary dataset: [`opennyaiorg/Indian_Legal_Documents`](https://huggingface.co/datasets/opennyaiorg/Indian_Legal_Documents) or [`law-ai/ILDC`](https://huggingface.co/datasets/law-ai/ILDC_multi)**
- Indian Legal Document Corpus (ILDC) — contains Indian Supreme Court case documents with binary labels (accepted/rejected)
- Published in a peer-reviewed ACL paper

**You'll need to:**
1. Convert raw case documents into instruction-response pairs for SFT
2. Create prompts like: *"Given the following case summary, predict whether the petition will be accepted or rejected and explain your reasoning."*
3. Use the actual judgment as the target output

### What Makes This Challenging

- **Long documents**: Legal cases are long. You'll need to learn about context window management and summarization.
- **Domain-specific language**: Legal terminology requires domain adaptation.
- **Evaluation is subjective**: You'll need to design a rubric for evaluating reasoning quality.
- **Dataset preparation**: Converting raw legal data into instruction-response format is real-world data engineering.

### Implementation Outline

1. **Data Collection & Prep** (2-3 days)
   - Download ILDC dataset
   - Write Python scripts to convert cases into SFT format
   - Create train/validation/test splits
   - Handle long documents (truncation or summarization)

2. **Fine-Tuning** (1-2 days)
   - QLoRA on Llama 3.1 8B via Unsloth on Colab
   - Experiment with `r=16` vs `r=32` vs `r=64`
   - Try different learning rates and epochs

3. **Evaluation** (2-3 days)
   - Binary accuracy on judgment prediction
   - Qualitative evaluation of reasoning quality
   - Compare against base model (zero-shot and few-shot)
   - Create a mini evaluation dataset with gold-standard reasoning

4. **Documentation & Publication** (1-2 days)
   - Clean Colab notebook with clear documentation
   - Model card on HuggingFace
   - Write a short blog post explaining your approach and results
   - Publish adapter weights on HuggingFace Hub

### Deliverables

- [ ] Custom-curated dataset in SFT format published on HuggingFace
- [ ] Fine-tuned model adapter on HuggingFace Hub
- [ ] Evaluation report with metrics and sample comparisons
- [ ] Clean, documented Colab notebook
- [ ] Blog post / README documenting the project
- [ ] (Bonus) A small Gradio/Streamlit demo app

### Why Not Just Another "Sentiment Analysis" Project?

I'm being deliberately opinionated here. Sentiment analysis, text classification, chatbot fine-tuning—these are done by thousands of people. They're great for learning (that's Project 1) but won't make you stand out. An Indian Legal Judgment Prediction model:
- Shows you can work with messy, real-world data
- Demonstrates domain expertise
- Is genuinely novel enough to be a conversation starter
- Has actual societal relevance

> **Alternative challenging project if legal doesn't interest you:** Fine-tune a model on Indian language data (Hindi/Marathi etc.) for translation or code-switching, or fine-tune a model on your own WhatsApp/Telegram chat history to create a "digital twin" chatbot (fun, technically interesting, and very unique).

---

## 10. Recommended Resources

### Essential Reading
- [LoRA Paper](https://arxiv.org/abs/2106.09685) — at least the Introduction and Method sections
- [QLoRA Paper](https://arxiv.org/abs/2305.14314) — same treatment
- [Unsloth Official Docs](https://docs.unsloth.ai/) — their Colab notebooks are the best starting point
- [HuggingFace PEFT Documentation](https://huggingface.co/docs/peft) — reference docs for the PEFT library

### Video Tutorials
- Search YouTube for "Unsloth fine-tuning tutorial 2025" — there are several excellent walkthroughs
- [HuggingFace Course](https://huggingface.co/learn/nlp-course) — free, comprehensive

### Tools You'll Use
| Tool | Purpose |
|---|---|
| **Unsloth** | Fast, memory-efficient fine-tuning (Colab) |
| **HuggingFace Transformers** | Model loading, tokenization |
| **HuggingFace PEFT** | LoRA/QLoRA implementation |
| **HuggingFace TRL** | SFTTrainer for supervised fine-tuning |
| **HuggingFace Datasets** | Easy dataset loading |
| **bitsandbytes** | 4-bit/8-bit quantization |
| **Ollama / llama.cpp** | Running models locally on your Mac |
| **Weights & Biases** (optional) | Experiment tracking |

### Communities
- [r/LocalLLaMA](https://reddit.com/r/LocalLLaMA) — Very active community for local LLM fine-tuning
- [Unsloth Discord](https://discord.gg/unsloth) — Direct help from the Unsloth team
- [HuggingFace Forums](https://discuss.huggingface.co/) — Community support

---

## Summary: Your Action Plan

```
Week 1:  Conceptual learning + Hello World fine-tuning run
Week 2:  Project 1 (Python Q&A Assistant) — learn the full pipeline
Week 3:  Project 2 data prep + initial fine-tuning runs
Week 4:  Project 2 evaluation, documentation, publishing
```

> **Remember:** The goal isn't to get a perfect model. The goal is to deeply understand the WHY behind each decision—why QLoRA over LoRA, why r=16, why this learning rate, why this dataset format. That understanding is what makes you stand out, not the model itself.

---

*Last updated: February 28, 2025*
