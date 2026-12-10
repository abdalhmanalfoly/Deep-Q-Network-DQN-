# The Curious CartPole — Mastering Balance with Q-Learning (DQN)

Course project for **Computational Cognitive Science (Fall 2026, Prof. Alaa E. Abdel-Hakim)**.
A Deep Q-Network (DQN) with experience replay and a target network is trained to solve Gymnasium's
`CartPole-v1`, followed by visual analysis, hyperparameter/architecture experiments and a report that
relates the algorithm to cognitive neuroscience (dopamine ≈ TD error, replay ≈ memory consolidation, …).

## Project structure

```
cartpole_project/
├── pyproject.toml         # Packaging config: `cartpole-dqn` wheel + `cartpole-dqn` CLI
├── cartpole_dqn/          # Installable wrapper package (bundles the trained checkpoint)
├── dqn_cartpole.py        # Core module: ReplayBuffer, DQN (+Deep/Wide), train_batch (Bellman update),
│                          #   train_episode, train_dqn, validate_agent, plots, save/load model,
│                          #   hyperparameter_sweep(), compare_architectures(), run_main_experiment()
├── run_experiments.py     # Command-line entry point that reproduces every result
├── CartPole_DQN.ipynb     # Notebook covering Stages 1-5 (executed; outputs are stored in the file)
├── Project_Report.docx    # Project report (team names / repository link are placeholders)
├── requirements.txt       # Dependencies
├── tests/test_dqn.py      # Unit tests (replay buffer, Bellman target, epsilon, validation, save/load, pipeline)
├── results/
│   ├── cartpole_dqn.pth           # trained model (best-validation checkpoint)
│   ├── main_hist.json, main_summary.json, random.json   # main run + random baseline
│   ├── sweep_results.json/.csv    # Task 5.1 (learning rate x hidden size, buffer capacity)
│   ├── architecture_results.json/.csv   # Task 5.2 (Shallow / Deep / Wide)
│   ├── summary_tables.md          # comparison tables generated from the JSON results
│   └── sweep_*.json               # earlier run of the same experiments, kept as a cross-check
└── figures/               # learning curves, policy, epsilon/TD error, heatmaps, architecture/buffer curves, GIF
```

## Installation

Python 3.10+ is required (developed and tested with 3.12). CPU is enough.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install notebook                 # or: pip install jupyterlab   (only to open the notebook in a browser)
```

## Install the packaged model (GitHub Release)

Each release ships a Python wheel that bundles the trained checkpoint
(`cartpole_dqn/models/cartpole_dqn.pth`), the implementation module and a CLI:

```bash
pip install https://github.com/abdalhmanalfoly/Deep-Q-Network-DQN-/releases/download/v1.0.1/cartpole_dqn-1.0.1-py3-none-any.whl
cartpole-dqn --episodes 5            # greedy run of the bundled agent
cartpole-dqn --gif agent.gif         # also record a GIF
```

Or from Python:

```python
from cartpole_dqn import load_bundled_model

net, train_rewards, val_rewards = load_bundled_model()
```

## Run the Python module

```bash
python run_experiments.py --main     # random baseline + main DQN run + curves, policy plot, GIF  (~1 min)
```

or from Python:

```python
import dqn_cartpole as d
net, history, best_state = d.train_dqn(episodes=300, epsilon_decay=60, seed=0)   # train
net.load_state_dict(best_state)                                                   # best-validation checkpoint
d.save_model(net, history["train"], history["val"], "results/cartpole_dqn.pth")
net, train_rewards, val_rewards = d.load_model("results/cartpole_dqn.pth")        # load
d.record_gif(net, "figures/cartpole_agent.gif")
```

## Run the Jupyter notebook

```bash
jupyter notebook CartPole_DQN.ipynb      # start it from the project folder; run cells top to bottom
```

In the first cell, `RERUN_MAIN` and `RERUN_EXPERIMENTS` choose between loading the saved results from `results/`
(fast, default) and retraining everything. All tables and figures in the notebook are computed from the result files.
To execute it headlessly: `jupyter nbconvert --to notebook --execute --inplace CartPole_DQN.ipynb`.

## Reproduce the experiments

```bash
python run_experiments.py --all                  # main run + Task 5.1 + Task 5.2 (about 12-15 min on one CPU core)
python run_experiments.py --sweep                # Task 5.1 only  -> results/sweep_results.json/.csv
python run_experiments.py --arch                 # Task 5.2 only  -> results/architecture_results.json/.csv
python run_experiments.py --plots                # rebuild tables + figures from the saved JSON files
python run_experiments.py --sweep --seeds 0 1 2  # several seeds per configuration (mean over seeds)
python run_experiments.py --all --no-resume      # ignore cached results and retrain everything
python run_experiments.py --sweep --time-budget 150   # stop after ~150 s; re-run the same command to resume
python run_experiments.py --quick --results-dir /tmp/r --figures-dir /tmp/f   # tiny smoke test
```

Sweeps save after every configuration and skip configurations already finished, so an interrupted run can be resumed.
Training is seeded; on a given machine/library version, repeating a run gives identical numbers.

What is run:
- **Task 5.1 `hyperparameter_sweep()`**: learning rate ∈ {1e-2, 1e-3, 1e-4} × hidden size ∈ {64, 128, 256}
  (buffer 10 000), plus replay-buffer capacity ∈ {1 000, 10 000, 50 000} (lr 1e-3, hidden 128). The shared base
  configuration is trained once.
- **Task 5.2 `compare_architectures()`**: Shallow (4-128-128-2), Deep (4-256-128-64-2), Wide (4-512-2).
- Each configuration: 200 episodes; the best-validation checkpoint is evaluated on 20 fresh episodes (`eval_reward`).

## Tests

```bash
python -m unittest discover -s tests -v
```

## Notes on the implementation

- Training and validation use **separate environment instances** with different seeds; validation is greedy (ε = 0, no learning).
- Bellman target `r + γ·max Q_target(s', a')·(1 − done)`; only true termination stops bootstrapping (not the 500-step time limit).
- The target network is synchronised every 10 episodes; ε decays exponentially per episode.
- The final model is the best-validation checkpoint.
- Fixes relative to the starter code in the assignment PDF: undefined `step` variable in `train_episode`, validation on the training
  environment, `save_model` relying on globals, time-limit truncation treated as terminal, `convergence_episode` returning 0 when never
  solved, and a buffer-size sweep that was declared but never run.

## Limitations

- Sweep results use one seed by default, so differences between configurations are indicative, not statistically conclusive
  (use `--seeds 0 1 2` for more).
- Vanilla DQN is unstable on CartPole: performance can collapse after reaching the solved threshold (see the learning curves).
- Rendering a window (`render_mode="human"`) needs a display; GIF recording uses `rgb_array` and works headless.
