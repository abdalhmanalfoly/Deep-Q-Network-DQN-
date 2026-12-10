"""Command-line runner for the bundled CartPole DQN agent.

Examples
--------
cartpole-dqn                          # 5 greedy episodes, seed 123
cartpole-dqn --episodes 20            # 20 episodes
cartpole-dqn --gif agent.gif          # also record a GIF
"""
import argparse

import gymnasium as gym
import numpy as np

from . import load_bundled_model


def run_episode(env, net, seed=None):
    """Run one greedy episode and return its total reward."""
    state, _ = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        state, reward, terminated, truncated, _ = env.step(net.act(state, 0.0))
        total += reward
        done = terminated or truncated
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the bundled CartPole DQN agent (greedy policy).")
    parser.add_argument("--episodes", type=int, default=5, help="number of episodes to run (default: 5)")
    parser.add_argument("--seed", type=int, default=123, help="first environment seed (default: 123)")
    parser.add_argument("--gif", default=None, help="optional path for a recorded GIF")
    args = parser.parse_args(argv)

    net, _, _ = load_bundled_model()

    if args.gif:
        from dqn_cartpole import record_gif

        frames = record_gif(net, args.gif)
        print(f"Saved {args.gif} ({frames} frames)")

    env = gym.make("CartPole-v1")
    try:
        rewards = [run_episode(env, net, args.seed + i) for i in range(args.episodes)]
    finally:
        env.close()

    print(
        f"episodes={args.episodes} mean={np.mean(rewards):.1f} "
        f"min={np.min(rewards):.0f} max={np.max(rewards):.0f}"
    )
    return rewards


if __name__ == "__main__":
    main()
