# Rocket Lander

Train, evaluate, and visualize reinforcement-learning agents for Gymnasium's
`LunarLander-v3`. The project uses Proximal Policy Optimization (PPO) from
Stable-Baselines3 and includes reward-design experiments, a custom rocket hull,
and an optional visual-only lander skin.

## What is included

- **Reward experiments:** baseline training plus time-penalty, progress-shaped,
  and intentionally flawed reward-hacking variants.
- **Careful evaluation:** vectorized training, periodic evaluation on the
  original Gymnasium reward, checkpoints, and a project-specific stable-touchdown
  metric.
- **Environment options:** optional wind and turbulence, and an optional
  rocket-shaped collision hull.
- **Visualization:** watch a policy live, record episodes as MP4, or apply a
  decorative rocket skin to RGB frames without changing the environment physics.
- **Saved examples:** trained PPO models, TensorBoard logs, evaluation CSVs, and
  sample videos are included in this repository.

The standard Gymnasium lander has an 8-value observation and 4 discrete
actions. The custom visual skin changes only rendered frames; the rocket-shaped
hull, by contrast, changes the environment's lander geometry.

## Requirements and setup

Python 3.11 is recommended. From the project directory, create and activate a
virtual environment, then install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, use the equivalent activation command:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that Gymnasium, Box2D, and Stable-Baselines3 are available:

```bash
python check_setup.py
```

## Train a policy

### Reward-design experiments

Train the baseline for 200,000 environment steps (the default):

```bash
python train.py
```

Choose a reward experiment and optionally adjust the run:

```bash
python train.py --experiment progress --timesteps 200000 --seed 42
python train.py --experiment time_penalty
python train.py --experiment reward_hack
```

Supported `--experiment` values are `baseline`, `time_penalty`,
`reward_hack`, and `progress`. The `reward_hack` experiment is deliberately
flawed: its bonus can make hovering more rewarding than landing, so it is
included to demonstrate reward misspecification, not as a recommended design.

Continue a run from its saved model by using the same experiment name:

```bash
python train.py --experiment baseline --timesteps 100000 --resume
```

Models are saved under `models/` and TensorBoard logs under `logs/`.

### Carefully evaluated training

`train_accurate.py` uses four parallel environments, periodic evaluation on the
original Gymnasium reward, and checkpoint saving:

```bash
python train_accurate.py --timesteps 1000000
```

Optional environment settings:

```bash
python train_accurate.py --wind
python train_accurate.py --rocket-shape
python train_accurate.py --rocket-shape --wind
```

Each setting has its own model and log profile (for example,
`models/accurate/` or `models/rocket_shape_wind/`). The best evaluation
checkpoint is saved as `best_model.zip` when available; the final checkpoint is
saved as `final_model.zip`. Use `--resume` to continue from the profile's
`best_model.zip`.

## Evaluate a policy

Evaluate one of the reward-experiment models on fresh episodes using the
original LunarLander reward:

```bash
python evaluate.py --experiment baseline --episodes 10
```

The episode scores are written to `results/<experiment>_evaluation.csv`.
Evaluate the carefully trained profile with:

```bash
python evaluate_accurate.py --episodes 50
python evaluate_accurate.py --rocket-shape --wind
```

The careful evaluator reports both the official-style reward threshold
(`reward >= 200`) and a separate project-specific stable-touchdown metric.
These are different criteria; the latter checks touchdown, leg contact,
position, angle, and velocity.

## Watch and record an episode

Watch a reward-experiment policy in a live window:

```bash
python play.py --experiment baseline
```

Watch a carefully trained profile:

```bash
python play_accurate.py
python play_accurate.py --rocket-shape --wind
```

Use the visual-only skin with an existing model:

```bash
python play_visual.py --model models/baseline_ppo.zip
```

Record an episode as an MP4:

```bash
python record_video.py --experiment baseline
python record_accurate.py --rocket-shape --wind
python record_visual.py --model models/baseline_ppo.zip
```

Recordings are saved under `videos/`. To check that the visual wrapper leaves
observations, rewards, and episode endings unchanged, run:

```bash
python verify_visual_only.py
```

An included example recording is
[the visual rocket landing](videos/visual_rocket/lunar_explorer_ai_landing-episode-0.mp4).

## Project layout

| Path | Purpose |
| --- | --- |
| `train.py` | PPO training with reward-design experiments |
| `train_accurate.py` | Vectorized PPO training with periodic evaluation |
| `reward_wrappers.py` | Custom reward wrappers |
| `rocket_physics.py` | Optional rocket-shaped lander environment |
| `rocket_visuals.py` | Visual-only rocket skin |
| `evaluate.py`, `evaluate_accurate.py` | Evaluation scripts |
| `play*.py`, `watch_random.py` | Live policy and random-agent demos |
| `record*.py` | Episode video recording |
| `models/` | Saved PPO models and checkpoints |
| `logs/` | TensorBoard training and evaluation data |
| `results/` | Evaluation CSV files |
| `videos/` | Recorded episode videos |

To inspect training curves, run:

```bash
tensorboard --logdir logs
```
