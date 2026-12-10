# 03 — Deep RL Course: From-Scratch Policy Gradients, PPO & Robotics Control

- **Course URL**: https://huggingface.co/learn/deep-rl-course
- **Automated Verification & Certification Spaces**:
  - Progress Tracker: `https://huggingface.co/spaces/ThomasSimonini/Check-my-progress-Deep-RL-Course`
  - Certificate Generator: `https://huggingface.co/spaces/huggingface-projects/Deep-RL-Course-Certification`
- **Automated Grading Criteria**: The certification Space queries the Hugging Face Hub API for `model-index` evaluation results (`score = mean_reward - std_reward`) across **11 required environments**:
  - **>= 9 / 11 passed (81.82%)** → **Certificate of Completion**
  - **11 / 11 passed (100.0%)** → **Certificate of Excellence (Honors)**

## Graded Hub Models & Implementation Tracker

### Core Algorithmic & Robotics Track (Deep Implementation Focus)
- [ ] **1. Unit 1 — `LunarLander-v2`** (`Stable-Baselines3` PPO baseline) | Passing threshold: `>= 200`
- [ ] **2. Unit 2 — `Taxi-v3`** (**Tabular Q-Learning coded from scratch in NumPy**) | Passing threshold: `>= 4.5`
- [ ] **3. Unit 3 — `SpaceInvadersNoFrameskip-v4`** (`RL-Baselines3-Zoo` Atari CNN DQN) | Passing threshold: `>= 200`
- [ ] **4. Unit 4a — `CartPole-v1`** (**`REINFORCE` Policy Gradient coded from scratch in PyTorch**) | Passing threshold: `>= 350`
- [ ] **5. Unit 4b — `Pixelcopter-PLE-v0`** (**`REINFORCE` coded from scratch in PyTorch**) | Passing threshold: `>= 5`
- [ ] **6. Unit 6 — `PandaReachDense-v3`** (7-DOF Franka Panda robotic arm `A2C` + `VecNormalize` in `panda-gym`) | Passing threshold: `>= -3.5`
- [ ] **7. Unit 8 Part 1 — `LunarLander-v2`** (**Single-file `CleanRL`-style `PPO` coded from scratch in PyTorch**) | Passing threshold: valid Hub push (target `>= 200`)
- [ ] **8. Unit 8 Part 2 — `doom_health_gathering_supreme`** (`Sample Factory` high-throughput async pixel PPO on 3D `VizDoom`) | Passing threshold: `>= 5`

### Unity `ML-Agents` Environments (Completes 9/11 or 11/11 Honors Threshold)
- [ ] **9. Unit 5a — `SnowballTarget`** (Unity 3D PPO) | Passing threshold: valid Hub model card push (no minimum score threshold)
- [ ] **10. Unit 5b — `Pyramids`** (Unity 3D PPO + Curiosity intrinsic reward) | Passing threshold: valid Hub model card push (no minimum score threshold)
- [ ] **11. Unit 7 — `SoccerTwos`** (Unity `MA-POCA` 2v2 Multi-Agent Self-Play; run locally to avoid Colab idle timeouts) | Passing threshold: valid Hub model card push (no minimum score threshold)

## Engineering Notes
- Use a Python 3.10 virtual environment when running legacy `ML-Agents` (Units 5 & 7) and `gym-pygame` (Unit 4) dependencies in Colab.
- Ensure every pushed checkpoint uses standardized `model-index` YAML metadata and embeds an MP4 evaluation rollout replay on its Hugging Face Model Card.
