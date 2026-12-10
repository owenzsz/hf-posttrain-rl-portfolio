# 04 — Training Agents Course & Capstone Portfolio Space

- **Course URL**: https://huggingface.co/learn/training-agents-course
- **Upstream Scripts**: https://github.com/huggingface/training-agents-course
- **Scope in Roadmap**: Apply **assistant-turn trajectory loss masking, statistical paired evaluations, and verifiable execution-reward `GRPO`** to post-train an open-weight coding agent (`Qwen/Qwen3-1.7B`), culminating in an interactive **ZeroGPU comparison Space**.

## Implementation & Capstone Checklist

### Part A — Multi-Turn Coding Agent Post-Training (`hf jobs`)
- [ ] **Unit 0 (Onboarding & Security Setup)**:
  - [ ] Install `uv` and `hf` CLI; provision a scoped **Fine-grained HF Token** (repository read/write/create + `Jobs` execution only; never expose tokens inside model-generated code sandboxes)
  - [ ] Verify `cpu-basic` job execution and `Trackio` experiment logging
- [ ] **Unit 1 (Foundations & Statistical Baseline)**:
  - [ ] Study multi-turn tool-use trajectory tokenization, assistant-only loss masks, and paired confidence intervals
  - [ ] Evaluate base `Qwen/Qwen3-1.7B` with the `run_python` sandbox tool across 257 held-out `MBPP` problems (~`0.49` expected baseline)
- [ ] **Unit 2 (SFT on Multi-Turn Agent Traces)**:
  - [ ] Post-train `Qwen/Qwen3-1.7B` on teacher coding trajectories (preserving Qwen3 `<think>` formatting and loss masks) and log runs to a `Trackio` Space
  - [ ] Run paired evaluation against base `Qwen/Qwen3-1.7B` in the same job (targeting ~`+0.24` `MBPP` gain)
- [ ] **Capstone Extension (Verifiable Execution RL)**:
  - [ ] Extend the SFT checkpoint with a **`GRPO`** stage driven by sandbox unit-test pass rewards, comparing `Base` vs. `SFT` vs. `SFT + GRPO` with 95% confidence intervals
- [ ] **Blind-Evaluated Certification**:
  - [ ] Publish the merged `Qwen/Qwen3-1.7B` checkpoint and submit for the official **Fundamentals Certificate** blind `MBPP` evaluation (requires `>= +0.03` gain over base with 95% CI `> 0`) upon Unit 4 release

### Part B — Public Portfolio Deliverables
- [ ] **1. Hugging Face Model Cards**: Document dataset/trace curation, hyperparameters, `Trackio` loss/reward curves, and paired 95% CI benchmark gains in English
- [ ] **2. Interactive ZeroGPU Gradio Space**: Side-by-side comparison of base `Qwen3-1.7B` / `gemma-3-1b-it` vs. post-trained reasoning & coding-agent checkpoints
- [ ] **3. GitHub Portfolio Polish**: Clean reproducible scripts, architectural derivations (`REINFORCE` -> `CleanRL PPO` -> `DPO` & `GRPO`), and verified certificate links
- [ ] **4. Technical Write-Up**: End-to-end engineering post covering from-scratch RL foundations through multi-turn agent post-training
