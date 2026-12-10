# 02 — a smol course: LLM & VLM Post-Training Stack

- **Course URL**: https://huggingface.co/learn/smol-course
- **Scope in Roadmap**: Master the modern open-source post-training stack (`TRL`, `PEFT`/`LoRA`, `Trackio`, and `LightEval`) across `HuggingFaceTB/SmolLM3-3B` and `HuggingFaceTB/SmolVLM2-2.2B`, earn **three official unit certificates**, and publish reproducible evaluation results to the official leaderboard.
- **Curriculum Note**: Units 1–4 are live on Hugging Face Learn (reinforcement learning post-training is covered via `03-deep-rl-course/` and `01-llm-course/` Chapter 12). All LoRA / 4-bit experiments run cleanly on 16GB T4 GPUs (Colab / Kaggle) or `hf jobs`.

## Implementation & Study Checklist

### Stage 1 — Supervised Fine-Tuning (SFT)
- [ ] **Unit 1 (Instruction Tuning)**:
  - [ ] Chat template formatting and assistant-only loss masking on `HuggingFaceTB/smoltalk2`
  - [ ] Fine-tune `HuggingFaceTB/SmolLM3-3B` with `SFTTrainer` + `LoRA` and log curves via `Trackio`
  - [ ] Claim **Unit 1 (SFT) Official Certificate** (`spaces/smol-course/unit_1_quiz`)

### Stage 3 — Preference Alignment, Multimodal VLMs & Benchmarking
- [ ] **Unit 2 (Preference Alignment)**:
  - [ ] Derive `DPO` loss from the Bradley-Terry preference model and KL-constrained RLHF objective
  - [ ] Align `SmolLM3-3B` using `DPOTrainer` (`Anthropic/hh-rlhf`) with hyperparameter ablations (`beta`, learning rate)
  - [ ] Claim **Preference Alignment Official Certificate** (`spaces/smol-course/unit_3_quiz`)
- [ ] **Unit 3 (Vision Language Models)**:
  - [ ] Study VLM architecture (SigLIP/CLIP vision encoder + projection connector + causal LM decoder)
  - [ ] Run 4-bit `bitsandbytes` + LoRA SFT/DPO post-training on `HuggingFaceTB/SmolVLM2-2.2B`
  - [ ] Claim **VLMs Official Certificate** (`spaces/smol-course/unit_4_quiz`)
- [ ] **Unit 4 (Model Evaluation) & Leaderboard Submission**:
  - [ ] Run reproducible `LightEval` suites (`GSM8K`, `ARC`, `HellaSwag`, `TruthfulQA`) and push `details_<user>__<model>` evaluation datasets to Hugging Face Hub
  - [ ] Open a Pull Request to `spaces/smol-course/leaderboard` (`submissions.json`) with the exact evaluation command and metrics
