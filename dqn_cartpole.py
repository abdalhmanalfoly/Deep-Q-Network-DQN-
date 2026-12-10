"""Curious CartPole - DQN module (Computational Cognitive Science, Fall 2026).

Fixes vs. the starter code in the PDF:
  * train_episode used an undefined `step` variable -> epsilon is now passed in.
  * Validation used the *training* env -> a separate evaluation env (different seed).
  * save_model used globals -> rewards are passed explicitly.
  * target update was only every N episodes with no bootstrapping signal on `terminated`
    vs `truncated` -> we only zero the bootstrap on true termination (not time-limit).
  * convergence_episode returned 0 when never solved -> now returns None.
  * buffer_sizes were defined in the sweep but never used -> separate buffer sweep.
"""
import csv, json, os, random, time
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
import gymnasium as gym
import matplotlib.pyplot as plt

torch.set_num_threads(1)
ENV_ID = "CartPole-v1"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ---------------- Stage 2: replay buffer + network ----------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity, self.buffer, self.position = capacity, [], 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        s, a, r, ns, d = zip(*[self.buffer[i] for i in idx])
        return (np.array(s, dtype=np.float32), np.array(a), np.array(r, dtype=np.float32),
                np.array(ns, dtype=np.float32), np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.action_dim = action_dim
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim))

    def forward(self, x):
        return self.network(x)

    def act(self, state, epsilon=0.0):
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            q = self.forward(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
            return q.argmax().item()


class DeepDQN(DQN):
    def __init__(self, state_dim, action_dim, hidden_dim=None):
        super().__init__(state_dim, action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, action_dim))


class WideDQN(DQN):
    def __init__(self, state_dim, action_dim, hidden_dim=None):
        super().__init__(state_dim, action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(), nn.Linear(512, action_dim))


# ---------------- Stage 3: Bellman update, training, validation ----------------
def train_batch(q_net, target_net, optimizer, buffer, batch_size, gamma):
    s, a, r, ns, d = buffer.sample(batch_size)
    s, ns = torch.from_numpy(s), torch.from_numpy(ns)
    a = torch.as_tensor(a, dtype=torch.long).unsqueeze(1)
    r = torch.from_numpy(r).unsqueeze(1)
    d = torch.from_numpy(d).unsqueeze(1)
    current_q = q_net(s).gather(1, a)
    with torch.no_grad():
        next_q = target_net(ns).max(1, keepdim=True)[0]
        target_q = r + gamma * next_q * (1 - d)          # Bellman target
    td_error = target_q - current_q                      # "dopamine" signal
    loss = nn.MSELoss()(current_q, target_q)
    optimizer.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
    optimizer.step()
    return loss.item(), td_error.abs().mean().item()


def validate_agent(eval_env, q_net, episodes=10, seed=None):
    """Greedy evaluation on a SEPARATE env (no exploration, no learning)."""
    rewards = []
    for ep in range(episodes):
        state, _ = eval_env.reset(seed=None if seed is None else seed + ep)
        total, done = 0.0, False
        while not done:
            state, r, term, trunc, _ = eval_env.step(q_net.act(state, 0.0))
            total += r; done = term or trunc
        rewards.append(total)
    return float(np.mean(rewards))


def epsilon_schedule(episode, start=1.0, end=0.01, decay=100):
    """Exponential epsilon decay (exploration -> exploitation)."""
    return end + (start - end) * np.exp(-episode / decay)


def train_episode(env, q_net, target_net, optimizer, buffer, epsilon, batch_size=64, gamma=0.99):
    """Run ONE training episode. Returns (episode_reward, mean_loss, mean_abs_td_error)."""
    state, _ = env.reset()
    total, done, ls, tds = 0.0, False, [], []
    while not done:
        a = q_net.act(state, epsilon)
        ns, r, term, trunc, _ = env.step(a)
        buffer.push(state, a, r, ns, float(term))        # only true termination stops bootstrapping
        state, total, done = ns, total + r, term or trunc
        if len(buffer) >= batch_size:
            l, td = train_batch(q_net, target_net, optimizer, buffer, batch_size, gamma)
            ls.append(l); tds.append(td)
    return total, (float(np.mean(ls)) if ls else np.nan), (float(np.mean(tds)) if tds else np.nan)


def train_dqn(episodes=300, arch=DQN, hidden_dim=128, lr=1e-3, buffer_capacity=10000,
              batch_size=64, gamma=0.99, target_update_freq=10, epsilon_start=1.0,
              epsilon_end=0.01, epsilon_decay=100, val_every=10, seed=0, verbose=True):
    """Full DQN training. Training env and validation env are separate instances with different seeds.
    Returns (q_net, history, best_state_dict) where best_state_dict is the best-validation checkpoint."""
    set_seed(seed)
    env, eval_env = gym.make(ENV_ID), gym.make(ENV_ID)
    env.reset(seed=seed); eval_env.reset(seed=seed + 1000)
    sd, ad = env.observation_space.shape[0], env.action_space.n
    q_net, target_net = arch(sd, ad, hidden_dim), arch(sd, ad, hidden_dim)
    target_net.load_state_dict(q_net.state_dict())
    opt = optim.Adam(q_net.parameters(), lr=lr)
    buf = ReplayBuffer(buffer_capacity)
    H = dict(train=[], val=[], loss=[], td=[], eps=[])
    best_val, best_state = -1, None
    for ep in range(episodes):
        eps = epsilon_schedule(ep, epsilon_start, epsilon_end, epsilon_decay)
        total, loss, td = train_episode(env, q_net, target_net, opt, buf, eps, batch_size, gamma)
        if ep % target_update_freq == 0:                 # periodic target-network synchronisation
            target_net.load_state_dict(q_net.state_dict())
        H["train"].append(total); H["eps"].append(eps); H["loss"].append(loss); H["td"].append(td)
        if ep % val_every == 0 or ep == episodes - 1:
            v = validate_agent(eval_env, q_net, 5)
            H["val"].append((ep, v))
            if v >= best_val:
                best_val = v; best_state = {k: t.clone() for k, t in q_net.state_dict().items()}
            if verbose and ep % (val_every * 5) == 0:
                print(f"Episode {ep:4d} | train {total:6.1f} | val {v:6.1f} | eps {eps:.3f}")
    env.close(); eval_env.close()
    return q_net, H, best_state


def convergence_episode(train_rewards, thr=195, window=20):
    m = np.convolve(train_rewards, np.ones(window) / window, mode="valid")
    idx = np.where(m >= thr)[0]
    return int(idx[0] + window) if len(idx) else None


# ---------------- Stage 4: visualization ----------------
def plot_training_progress(H, path=None, window=20):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(H["train"], alpha=.6); ax[0, 0].set_title("Training reward per episode")
    ma = np.convolve(H["train"], np.ones(window) / window, mode="valid")
    ax[0, 1].plot(ma, "r-", lw=2); ax[0, 1].set_title(f"Moving average (window={window})")
    ve, vr = zip(*H["val"])
    ax[1, 0].plot(ve, vr, "go-"); ax[1, 0].axhline(195, color="r", ls="--", label="Solved (195)")
    ax[1, 0].set_title("Validation reward (greedy, separate env)"); ax[1, 0].legend()
    ax[1, 1].plot(H["loss"]); ax[1, 1].set_title("Training loss (mean per episode)")
    for a in ax.flat: a.set_xlabel("Episode")
    plt.tight_layout()
    if path: plt.savefig(path, dpi=130); plt.close()
    return fig


def visualize_policy(q_net, path=None):
    pos = np.linspace(-2.4, 2.4, 40); ang = np.linspace(-0.21, 0.21, 40)
    grid = np.zeros((len(pos), len(ang)))
    for i, p in enumerate(pos):
        for j, a in enumerate(ang):
            grid[i, j] = q_net.act(np.array([p, 0, a, 0], dtype=np.float32))
    plt.figure(figsize=(7, 5))
    plt.imshow(grid.T, origin="lower", cmap="coolwarm", extent=[-2.4, 2.4, -.21, .21], aspect="auto")
    plt.colorbar(label="Action (0=Left, 1=Right)")
    plt.xlabel("Cart position"); plt.ylabel("Pole angle (rad)")
    plt.title("Learned policy (velocities = 0)")
    if path: plt.savefig(path, dpi=130); plt.close()


def record_gif(q_net, path="cartpole_agent.gif", max_frames=250):
    import imageio
    env = gym.make(ENV_ID, render_mode="rgb_array")
    s, _ = env.reset(seed=123); frames, done = [], False
    while not done and len(frames) < max_frames:
        frames.append(env.render())
        s, r, t, tr, _ = env.step(q_net.act(s, 0.0)); done = t or tr
    env.close()
    imageio.mimsave(path, frames[::2], fps=25)
    return len(frames)


# ---------------- model save/load ----------------
def save_model(q_net, training_rewards, validation_rewards, path="cartpole_dqn.pth", hidden_dim=128):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model_state_dict": q_net.state_dict(), "training_rewards": training_rewards,
                "validation_rewards": validation_rewards, "hidden_dim": hidden_dim}, path)
    print(f"Model saved to {path}")


def load_model(path="cartpole_dqn.pth", state_dim=4, action_dim=2, hidden_dim=None):
    """Load a DQN checkpoint. hidden_dim is read from the checkpoint when present (older
    checkpoints without it default to 128)."""
    ck = torch.load(path, weights_only=False)
    hd = hidden_dim or ck.get("hidden_dim", 128)
    net = DQN(state_dim, action_dim, hd); net.load_state_dict(ck["model_state_dict"]); net.eval()
    return net, ck["training_rewards"], ck["validation_rewards"]


# ======================= Stage 1 helper =======================
def run_random_agent(episodes=100, seed=0):
    """Baseline: uniformly random actions (seeded, so it is reproducible)."""
    env = gym.make(ENV_ID); env.action_space.seed(seed); env.reset(seed=seed)
    rewards = []
    for _ in range(episodes):
        env.reset(); total, done = 0.0, False
        while not done:
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            total += r; done = term or trunc
        rewards.append(total)
    env.close()
    return rewards


# ======================= Stage 5: experiments =======================
ARCHITECTURES = {"Shallow": DQN, "Deep": DeepDQN, "Wide": WideDQN}
HYPERPARAMS = {"learning_rates": [1e-2, 1e-3, 1e-4],
               "hidden_dims": [64, 128, 256],
               "buffer_sizes": [1000, 10000, 50000]}
BASE = dict(lr=1e-3, hidden_dim=128, buffer_capacity=10000)   # reference configuration
SWEEP_EPISODES, SWEEP_EPSILON_DECAY = 200, 50
EVAL_EPISODES, EVAL_SEED = 20, 9000      # fresh episodes for the final evaluation of each config


def _run_single(seed, episodes, **kw):
    """Train one configuration with one seed, then evaluate its best-validation checkpoint."""
    t0 = time.time()
    net, H, best = train_dqn(episodes=episodes, seed=seed, epsilon_decay=SWEEP_EPSILON_DECAY,
                             verbose=False, val_every=10, **kw)
    net.load_state_dict(best)
    eval_env = gym.make(ENV_ID)
    eval_reward = validate_agent(eval_env, net, EVAL_EPISODES, seed=EVAL_SEED); eval_env.close()
    return dict(seed=seed, best_val=max(v for _, v in H["val"]), eval_reward=eval_reward,
                final_train=float(np.mean(H["train"][-20:])), mean_train=float(np.mean(H["train"])),
                convergence_episode=convergence_episode(H["train"], 195, 20),
                secs=round(time.time() - t0, 1), train=H["train"], val=[list(x) for x in H["val"]])


def _aggregate(runs):
    agg = {}
    for k in ["best_val", "eval_reward", "final_train", "mean_train", "secs"]:
        v = [r[k] for r in runs]; agg[k] = float(np.mean(v)); agg[k + "_std"] = float(np.std(v))
    conv = [r["convergence_episode"] for r in runs if r["convergence_episode"] is not None]
    agg["convergence_episode"] = float(np.mean(conv)) if conv else None
    agg["solved_runs"] = f"{len(conv)}/{len(runs)}"
    return agg


def _run_config(name, group, config, seeds, episodes):
    arch = ARCHITECTURES[config.get("arch", "Shallow")]
    kw = {k: v for k, v in config.items() if k != "arch"}
    runs = [_run_single(s, episodes, arch=arch, **kw) for s in seeds]
    return dict(name=name, group=group, config=config, seeds=list(seeds), episodes=episodes,
                runs=runs, **_aggregate(runs))


def load_results(path):
    """Load a results JSON written by hyperparameter_sweep / compare_architectures."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def results_to_dataframe(results):
    """Flat table (one row per configuration, no per-episode curves)."""
    import pandas as pd
    rows = []
    for e in results.values():
        c = e["config"]
        rows.append(dict(group=e["group"], name=e["name"], arch=c.get("arch", "Shallow"),
                         lr=c.get("lr"), hidden_dim=c.get("hidden_dim"),
                         buffer_capacity=c.get("buffer_capacity"), seeds=len(e["seeds"]),
                         best_val=e["best_val"], eval_reward=e["eval_reward"],
                         final_train=e["final_train"], mean_train=e["mean_train"],
                         convergence_episode=e["convergence_episode"], solved_runs=e["solved_runs"],
                         secs=e["secs"]))
    return pd.DataFrame(rows)


def save_results(results, json_path):
    """Write results as JSON (full, with curves) and CSV (summary table)."""
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(results, f)
    if results:
        results_to_dataframe(results).to_csv(os.path.splitext(json_path)[0] + ".csv", index=False)


def _run_plan(plan, json_path, seeds, episodes, resume, time_budget):
    """Run a list of (name, group, config) with caching/resume. Saves after every configuration."""
    results = load_results(json_path) if resume else {}
    t0, complete = time.time(), True
    for name, group, config in plan:
        old = results.get(name)
        if old and old["seeds"] == list(seeds) and old["episodes"] == episodes:
            print(f"[skip ] {name} (cached)"); continue
        if time_budget is not None and time.time() - t0 > time_budget:
            complete = False; print(f"[pause] time budget reached before {name}; re-run to resume"); break
        print(f"[train] {name} ...", flush=True)
        results[name] = _run_config(name, group, config, seeds, episodes)
        e = results[name]
        print(f"        best_val={e['best_val']:.1f} eval={e['eval_reward']:.1f} "
              f"final_train={e['final_train']:.1f} conv={e['convergence_episode']} ({e['secs']:.0f}s)", flush=True)
        save_results(results, json_path)
    save_results(results, json_path)
    return results, complete


def _cfg_name(lr, hidden, buffer):
    return f"lr={lr:g}|hidden={hidden}|buffer={buffer}"


def hyperparameter_sweep(results_dir="results", hyperparams=None, episodes=SWEEP_EPISODES, seeds=(0,),
                         resume=True, time_budget=None):
    """Task 5.1. Trains every combination of learning_rate x hidden_dim (at the base buffer size) and every
    buffer capacity (at the base lr / hidden size). The base configuration appears in both sweeps and is
    trained once. Results -> <results_dir>/sweep_results.json + .csv. Returns (results, complete)."""
    hp = hyperparams or HYPERPARAMS
    plan, seen = [], set()
    def add(group, lr, h, b):
        n = _cfg_name(lr, h, b)
        if n not in seen:
            seen.add(n); plan.append((n, group, dict(lr=lr, hidden_dim=h, buffer_capacity=b)))
    for lr in hp["learning_rates"]:
        for h in hp["hidden_dims"]:
            add("lr_hidden", lr, h, BASE["buffer_capacity"])
    for b in hp["buffer_sizes"]:
        add("buffer", BASE["lr"], BASE["hidden_dim"], b)
    return _run_plan(plan, os.path.join(results_dir, "sweep_results.json"), seeds, episodes, resume, time_budget)


def compare_architectures(results_dir="results", episodes=SWEEP_EPISODES, seeds=(0,), resume=True,
                          time_budget=None):
    """Task 5.2. Trains and evaluates Shallow (4-128-128-2), Deep (4-256-128-64-2) and Wide (4-512-2).
    Results -> <results_dir>/architecture_results.json + .csv. Returns (results, complete)."""
    plan = []
    for n in ARCHITECTURES:
        cfg = dict(arch=n, lr=BASE["lr"], buffer_capacity=BASE["buffer_capacity"])
        if n == "Shallow":
            cfg["hidden_dim"] = BASE["hidden_dim"]
        plan.append((f"arch={n}", "architecture", cfg))
    return _run_plan(plan, os.path.join(results_dir, "architecture_results.json"), seeds, episodes,
                     resume, time_budget)


def _moving_avg(x, w=20):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def _mean_curve(entry):
    return np.mean([r["train"] for r in entry["runs"]], axis=0)


def plot_sweep_heatmaps(sweep, figures_dir="figures", hyperparams=None):
    """Heatmaps (lr x hidden) of best validation / final train / fresh-evaluation reward."""
    hp = hyperparams or HYPERPARAMS
    lrs, hs, b = hp["learning_rates"], hp["hidden_dims"], BASE["buffer_capacity"]
    os.makedirs(figures_dir, exist_ok=True)
    for metric, title, fname in [("best_val", "Best validation reward", "heat_best_val.png"),
                                 ("final_train", "Final train reward (last 20 ep)", "heat_final_train.png"),
                                 ("eval_reward", "Eval reward of best checkpoint (20 fresh ep)", "heat_eval_reward.png")]:
        M = np.array([[sweep.get(_cfg_name(lr, h, b), {}).get(metric, np.nan) for h in hs] for lr in lrs], dtype=float)
        plt.figure(figsize=(5.5, 4)); plt.imshow(M, cmap="viridis"); plt.colorbar()
        plt.xticks(range(len(hs)), hs); plt.yticks(range(len(lrs)), [f"{x:g}" for x in lrs])
        plt.xlabel("hidden_dim"); plt.ylabel("learning rate"); plt.title(title, fontsize=10)
        for i in range(len(lrs)):
            for j in range(len(hs)):
                if not np.isnan(M[i, j]):
                    plt.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="w")
        plt.tight_layout(); plt.savefig(os.path.join(figures_dir, fname), dpi=130); plt.close()


def plot_architecture_buffer(sweep, arch, figures_dir="figures", hyperparams=None):
    """Moving-average training curves: architectures (left) and replay-buffer sizes (right)."""
    hp = hyperparams or HYPERPARAMS
    os.makedirs(figures_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n in ARCHITECTURES:
        if f"arch={n}" in arch:
            ax[0].plot(_moving_avg(_mean_curve(arch[f"arch={n}"])), label=n)
    ax[0].set_title("Architectures: moving avg train reward"); ax[0].set_xlabel("Episode")
    if ax[0].get_legend_handles_labels()[0]: ax[0].legend()
    for bsz in hp["buffer_sizes"]:
        k = _cfg_name(BASE["lr"], BASE["hidden_dim"], bsz)
        if k in sweep:
            ax[1].plot(_moving_avg(_mean_curve(sweep[k])), label=f"buffer {bsz}")
    ax[1].set_title("Buffer size: moving avg train reward"); ax[1].set_xlabel("Episode")
    if ax[1].get_legend_handles_labels()[0]: ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(figures_dir, "arch_buffer.png"), dpi=130); plt.close()


def plot_eps_td(H, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(H["eps"], "orange"); ax[0].set_title("Epsilon schedule"); ax[0].set_xlabel("Episode")
    ax[1].plot(H["td"], "purple"); ax[1].set_title("Mean |TD error| per episode (dopamine analogue)")
    ax[1].set_xlabel("Episode")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def _md_table(df, floatfmt="{:.1f}"):
    cols = list(df.columns)
    def fmt(col, v):
        if v is None or (isinstance(v, float) and v != v):
            return "-"
        if col == "lr":
            return f"{v:g}"
        return floatfmt.format(v) if isinstance(v, float) else str(v)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(c, r[c]) for c in cols) + " |")
    return "\n".join(out)


def write_summary_tables(sweep, arch, results_dir="results"):
    """Comparison tables as Markdown (results/summary_tables.md); CSVs are written by save_results."""
    cols = ["lr", "hidden_dim", "buffer_capacity", "best_val", "eval_reward", "final_train",
            "convergence_episode", "solved_runs"]
    parts = []
    if sweep:
        df = results_to_dataframe(sweep)
        parts += ["## Learning rate x hidden size (buffer = %d)" % BASE["buffer_capacity"],
                  _md_table(df[df.group == "lr_hidden"][cols]), "",
                  "## Replay buffer capacity (lr = %g, hidden = %d)" % (BASE["lr"], BASE["hidden_dim"]),
                  _md_table(df[(df.lr == BASE["lr"]) & (df.hidden_dim == BASE["hidden_dim"])][cols]), ""]
    if arch:
        df = results_to_dataframe(arch)
        parts += ["## Architectures",
                  _md_table(df[["arch", "best_val", "eval_reward", "final_train", "convergence_episode",
                                "solved_runs", "secs"]]), ""]
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "summary_tables.md"), "w") as f:
        f.write("\n".join(parts))


# ======================= Main (Stages 1, 3, 4) experiment =======================
def run_main_experiment(results_dir="results", figures_dir="figures", episodes=300, seed=0,
                        epsilon_decay=60, random_episodes=100):
    """Random baseline + main DQN run + final evaluation + all Stage 1/3/4 artefacts."""
    os.makedirs(results_dir, exist_ok=True); os.makedirs(figures_dir, exist_ok=True)
    rr = run_random_agent(random_episodes, seed)
    json.dump(rr, open(os.path.join(results_dir, "random.json"), "w"))
    plt.figure(); plt.hist(rr, bins=20, color="steelblue", edgecolor="k")
    plt.title(f"Random agent rewards ({random_episodes} episodes)"); plt.xlabel("Reward")
    plt.savefig(os.path.join(figures_dir, "random_hist.png"), dpi=130); plt.close()
    net, H, best = train_dqn(episodes=episodes, seed=seed, epsilon_decay=epsilon_decay)
    net.load_state_dict(best)
    ev = gym.make(ENV_ID); final_eval = validate_agent(ev, net, 50, seed=5000); ev.close()
    save_model(net, H["train"], H["val"], os.path.join(results_dir, "cartpole_dqn.pth"))
    json.dump({k: (v if k != "val" else [list(x) for x in v]) for k, v in H.items()},
              open(os.path.join(results_dir, "main_hist.json"), "w"))
    plot_training_progress(H, os.path.join(figures_dir, "learning_curves.png"))
    visualize_policy(net, os.path.join(figures_dir, "policy.png"))
    plot_eps_td(H, os.path.join(figures_dir, "eps_td.png"))
    record_gif(net, os.path.join(figures_dir, "cartpole_agent.gif"))
    summary = dict(random_mean=float(np.mean(rr)), random_std=float(np.std(rr)), random_max=float(np.max(rr)),
                   solved_episode=convergence_episode(H["train"]), final20_train=float(np.mean(H["train"][-20:])),
                   final_eval_50=float(final_eval), best_val=max(v for _, v in H["val"]),
                   mean_abs_td_first30=float(np.nanmean(H["td"][:30])), mean_abs_td_last30=float(np.nanmean(H["td"][-30:])))
    json.dump(summary, open(os.path.join(results_dir, "main_summary.json"), "w"), indent=2)
    return summary
