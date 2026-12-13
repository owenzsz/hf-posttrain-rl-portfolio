# 04 — Training Agents Course & Capstone Portfolio Space

- **Course URL**: https://huggingface.co/learn/training-agents-course
- **Upstream Reference**: https://github.com/huggingface/training-agents-course
- **Scope in Roadmap**: Apply **assistant-turn trajectory loss masking, statistical paired evaluations, and verifiable execution-reward `GRPO`** to post-train an open-weight coding agent (`Qwen/Qwen3-1.7B`), culminating in an interactive **ZeroGPU comparison Space**.

---

## Directory Layout

```text
04-training-agents-capstone/
├── README.md
└── scripts/
    ├── unit0_setup_check.py         # Local Trackio smoke test + credential leak scanner
    ├── unit1_inspect_loss_mask.py   # CPU-only Qwen3 multi-turn trajectory & assistant loss-mask inspector
    ├── unit1_evaluate_mbpp.py       # Held-out MBPP multi-turn sandbox harness + 5,000-draw paired bootstrap CI
    └── unit1_evaluate_retention.py  # Paired GSM8K retention check for catastrophic-forgetting measurement
```

---

## Least-Privilege Security & Sandbox Isolation

Model-generated Python executes inside a live sandbox during evaluation and RL rollouts. To prevent credentials from entering stdout, logs, or published trajectory datasets:

1. **Scoped Fine-Grained Token**: Provision a dedicated Fine-grained Hugging Face token (`https://huggingface.co/settings/tokens`) restricted strictly to:
   - **Repositories**: *Read contents of your repos*, *Write contents/settings of your repos*, and *Create repos and read/write/manage repos created by this token*
   - **Jobs**: *Start and manage Jobs on your behalf*
   - Leave all Organization, Gated Repository, and Inference Provider scopes unchecked.
2. **Zero-Token Evaluation Jobs**:
   - **Public baseline (`Unit 1`)**: Omit `-s HF_TOKEN` completely; the container holds zero credentials.
   - **Private checkpoint evaluation (`Unit 2+`)**: Mount weights read-only from the platform host (`-v hf://<username>/<repo>:/models/trained:ro`) instead of passing `HF_TOKEN`.
3. **Environment Scrubbing & Pre-Push Scanning**:
   - `unit1_evaluate_mbpp.py` strips any environment variable matching `TOKEN|KEY|SECRET|PASSWORD` via `env_without_secrets()` before booting the 4-worker `coding_env` server.
   - Run `uv run 04-training-agents-capstone/scripts/unit0_setup_check.py --skip-trackio --scan 04-training-agents-capstone` prior to committing logs or publishing trace datasets.

---

## Reproducible Runbook (Units 0 & 1)

Run all commands below from the repository root (`hf-posttrain-rl-portfolio/`).

### 1. Unit 0 — Local Toolchain, Trackio & HF Jobs Smoke Test

```bash
# 1. Authenticate hf CLI with the scoped Fine-grained token
hf auth login
hf auth whoami

# 2. Zero-cost local check: scan workspace for leaked tokens & log a 50-step synthetic curve
uv run 04-training-agents-capstone/scripts/unit0_setup_check.py
uvx trackio show --project "training-agents-course"

# 3. Cloud CPU smoke check on HF Jobs (cpu-basic, ~1 min, < $0.01, zero tokens passed)
hf jobs run --flavor cpu-basic python:3.12 python -c "print('Hello from HF Jobs')"
```

### 2. Unit 1 — Local Loss-Mask Verification & Cloud MBPP Baseline

```bash
# 1. Zero-cost local CPU check: verify Qwen3 trajectory tokenization & assistant-only loss mask
uv run 04-training-agents-capstone/scripts/unit1_inspect_loss_mask.py
uv run 04-training-agents-capstone/scripts/unit1_inspect_loss_mask.py --error-recovery-demo

# 2. Cloud baseline evaluation: Qwen/Qwen3-1.7B across 257 MBPP problems x 3 rollouts
#    Hardware: l4x1 ($0.80/hr) | Timeout: 45m | Expected runtime: 10-15 min (~$0.20) | No token passed
hf jobs uv run \
  --flavor l4x1 \
  --timeout 45m \
  04-training-agents-capstone/scripts/unit1_evaluate_mbpp.py \
  --models Qwen/Qwen3-1.7B \
  --num-samples 3
```

Expected `Qwen/Qwen3-1.7B` baseline metrics (`temperature=1.0`, `enable_thinking=False`, 771 rollouts):
- **Mean fraction of hidden tests passed**: ~`0.486` (expected band `0.46`–`0.52`)
- **Tool-error recovery rate**: ~`26%`–`35%` of rollouts encountering an execution error recover to `1.0`

---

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
