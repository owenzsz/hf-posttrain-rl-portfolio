# 01 — LLM Course: Core Training Loops & GRPO Reasoning Models

- **Course URL**: https://huggingface.co/learn/llm-course
- **Scope in Roadmap**:
  - **Stage 1**: Complete **Chapters 1 & 3** to master native PyTorch + `Accelerate` distributed training loops and earn two foundational official certificates.
  - **Stage 3**: Complete **Chapters 11 & 12** to train a DeepSeek-R1-style reasoning model (`<think>` / `<answer>`) on `GSM8K` using `TRL` `GRPOTrainer`, `Unsloth`, and `vLLM`, alongside **Chapter 9** for Gradio Space deployment.

## Implementation & Study Checklist

### Part A — Stage 1: Transformer Internals & Native PyTorch Fine-Tuning
- [ ] **Chapter 1**: Encoder / Decoder / Seq2Seq architectures, two-phase LLM inference (prefill vs. autoregressive decode), and sampling strategies
  - [ ] Claim official certificate: `https://huggingface.co/learn/llm-course/chapter1/11`
- [ ] **Chapter 3**: Dataset tokenization (`datasets.map`), dynamic batch padding (`DataCollatorWithPadding`), `Trainer` baselines, and **custom PyTorch + `Accelerate` training and evaluation loops**
  - [ ] Push fine-tuned checkpoint and evaluation metrics to Hugging Face Hub
  - [ ] Claim official certificate: `https://huggingface.co/learn/llm-course/chapter3/7`

### Part B — Stage 3: LoRA SFT & GRPO Reasoning Post-Training
- [ ] **Chapter 11**: Chat templates, `TRL` `SFTTrainer`, and `PEFT` (`LoRA`) target-module configuration
  - *Engineering Note*: Skip the optional `chapter11/7` `sft_code_quiz` Space (`github.com/huggingface/course/issues/1270` documents a broken fallback to exact string matching due to a retired inference endpoint); official SFT certification is covered in `02-smol-course`.
- [ ] **Chapter 12 (Build Reasoning Models)**:
  - [ ] Derive **Group Relative Policy Optimization (`GRPO`)** against our from-scratch `PPO` implementation in `03-deep-rl-course/` (replacing the learned value Critic with group-normalized reward baselines)
  - [ ] Hands-on (`chapter12/6`): Fine-tune `google/gemma-3-1b-it` on `openai/gsm8k` using 4-bit QLoRA + `Unsloth` + `vLLM` with 5 verifiable XML format and math accuracy reward functions
  - [ ] Export and publish merged 16-bit weights + `GGUF` quantized artifacts to Hugging Face Hub with before/after `GSM8K` evaluation tables
