# Repository & Agent Guidelines

## Language Policy (Strict English-Only Deliverables)

- **100% English on GitHub & Hugging Face Hub**: All repository files (Markdown documentation, notes, scripts, Jupyter notebooks, code comments, docstrings), Git commit messages, branch names, Pull Request titles/descriptions, and Hugging Face Hub deliverables (Model Cards, Dataset Cards, Gradio Space UIs) **must be written strictly in clear, professional English** so the repository serves directly as a public engineering portfolio.
- **Chat Language**: When interacting with the user in conversation, match the user's chat language (e.g., Chinese for explanations and study Q&A) while keeping every file, commit, and artifact written to the repository or Hub in English.

## Repository Conventions & Security

- **Secrets & Tokens**: Never write or commit Hugging Face tokens (`hf_...`), API keys, or `.env` files to source files, notebooks, logs, or trace datasets. Inject credentials strictly via environment variables, `hf auth login`, or Space Secrets.
- **Model Weights & Checkpoints**: Keep Git lightweight. Push trained model weights, LoRA adapters, merged checkpoints, GGUF exports, and evaluation datasets to the Hugging Face Hub rather than committing binary weights here. Store reproducible training scripts, configs, benchmark tables, and technical write-ups in this repository.
- **Directory Scope**:
  - `01-llm-course/` — PyTorch + `Accelerate` training loops and `TRL` / `Unsloth` `GRPO` reasoning experiments
  - `02-smol-course/` — `SmolLM3-3B` SFT & DPO alignment, `SmolVLM2-2.2B` fine-tuning, and `LightEval` benchmarking
  - `03-deep-rl-course/` — From-scratch RL implementations (`Q-Learning`, `REINFORCE`, `CleanRL PPO`) and `panda-gym` / `VizDoom` control policies
  - `04-training-agents-capstone/` — Multi-turn tool-use post-training (`Qwen3-1.7B`) on `hf jobs` and the ZeroGPU interactive comparison Space
