# Hugging Face Post-Training & Deep RL Portfolio

End-to-end implementations, reproducible training scripts, evaluation benchmarks, and technical write-ups spanning **foundational Reinforcement Learning from scratch (`Q-Learning`, `REINFORCE`, `A2C`, `CleanRL PPO`)** to **modern LLM & VLM Post-Training (`SFT`, `DPO`, `GRPO` reasoning models, and multi-turn coding agents)**.

---

## Algorithmic Progression

```text
PyTorch + Accelerate Supervised Fine-Tuning (SFT)
   └──► Monte Carlo Policy Gradients from Scratch (REINFORCE)
          └──► Variance Reduction & Advantage Estimation (A2C / Robotics Control)
                 └──► Clipped Surrogate Objective from Scratch (Single-File CleanRL PPO)
                        ├──► Direct Preference Optimization (Closed-Form Implicit Reward Alignment)
                        ├──► Group Relative Policy Optimization (Critic-Free <think> Reasoning RL)
                        └──► Multi-Turn Agent Post-Training (Loss-Masked Trajectories & Verifiable Execution RL)
```

---

## Four-Stage Roadmap & Repository Structure

| Stage | Directory | Curriculum & Technical Focus | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Stage 1** | [`01-llm-course/`](./01-llm-course/)<br>[`02-smol-course/`](./02-smol-course/) | **LLM Course** (Ch 1, Ch 3) + **a smol course** (Unit 1)<br>Custom PyTorch + `Accelerate` training loops, chat templates, assistant-turn loss masking, `TRL` `SFTTrainer` + `LoRA` on `SmolLM3-3B`, and `LightEval` baselines | 3 official certificates, fine-tuned `SmolLM3-3B` SFT checkpoint on HF Hub, and `smol-course/leaderboard` PR |
| **Stage 2** | [`03-deep-rl-course/`](./03-deep-rl-course/) | **Deep RL Course** (Units 1–8)<br>From-scratch NumPy `Q-Learning`, from-scratch PyTorch `REINFORCE`, 7-DOF `panda-gym` robotic arm `A2C`, from-scratch `CleanRL PPO`, and `Sample Factory` asynchronous pixel `PPO` (`VizDoom`) | **Deep RL Certificate of Excellence (100%)** and 11 trained RL policies on HF Hub with embedded MP4 rollout replays |
| **Stage 3** | [`02-smol-course/`](./02-smol-course/)<br>[`01-llm-course/`](./01-llm-course/) | **a smol course** (Units 2–4: `DPO` + `SmolVLM2-2.2B` multimodal alignment) + **LLM Course** (Ch 12: `Unsloth` + `vLLM` + `GRPOTrainer` with verifiable math/XML rewards on `GSM8K`) | 2 official certificates (DPO & VLMs), aligned VLM checkpoint, and a `<think>` reasoning model (`gemma-3-1b-it` + GGUF export) |
| **Stage 4** | [`04-training-agents-capstone/`](./04-training-agents-capstone/) | **Training Agents Course** (Units 0–2 & blind-graded milestones)<br>Post-training `Qwen/Qwen3-1.7B` on multi-turn Python execution traces, paired 95% CI `MBPP` evaluation, verifiable execution `GRPO`, and a **ZeroGPU interactive comparison Space** | Paired-evaluated coding agent on HF Hub, `Trackio` training dashboard, and public side-by-side Gradio Space |

---

## Official Hugging Face Certifications Tracker

- [ ] **LLM Course — Chapter 1**: *Fundamentals of LLMs* (`spaces/huggingface-course/chapter_1_exam`)
- [ ] **LLM Course — Chapter 3**: *Fine-tuning Language Models* (`spaces/huggingface-course/unit_3_quiz`)
- [ ] **a smol course — Unit 1**: *Supervised Fine-Tuning (SFT)* (`spaces/smol-course/unit_1_quiz`)
- [ ] **Deep RL Course — Full Curriculum**: *Certificate of Completion (>=80%, 9/11 models)* / *Certificate of Excellence (100%, 11/11 models)* (`spaces/huggingface-projects/Deep-RL-Course-Certification`)
- [ ] **a smol course — Unit 3**: *Preference Alignment (DPO)* (`spaces/smol-course/unit_3_quiz`)
- [ ] **a smol course — Unit 4**: *Vision Language Models (VLMs)* (`spaces/smol-course/unit_4_quiz`)
- [ ] **Training Agents Course — Unit 4**: *Fundamentals Certificate* (blind paired evaluation on held-out `MBPP` problems against base `Qwen/Qwen3-1.7B`)

---

## Reproducibility & Security Notes

- **Credentials**: Fine-grained Hugging Face tokens and provider API keys are never stored in version control. Configure access locally via `hf auth login` or Space Secrets.
- **Artifact Hosting**: Heavy model checkpoints (`.safetensors`, `.gguf`) and `LightEval` trace datasets are published directly to the Hugging Face Hub; each subdirectory links its corresponding Hub repositories and evaluation cards.
