"""Command-line entry point that reproduces every result in the project.

Examples
--------
python run_experiments.py --all                 # main run + hyperparameter sweep + architectures (~15 min CPU)
python run_experiments.py --main                # random baseline, main DQN run, learning curves, policy, GIF
python run_experiments.py --sweep               # Task 5.1 (resumable: finished configs are skipped)
python run_experiments.py --arch                # Task 5.2
python run_experiments.py --plots               # rebuild tables/figures from saved JSON results
python run_experiments.py --sweep --seeds 0 1 2 # 3 seeds per configuration (slower, more reliable)
python run_experiments.py --quick --results-dir /tmp/r --figures-dir /tmp/f   # tiny smoke test
"""
import argparse, os
os.environ.setdefault("MPLBACKEND", "Agg")
import dqn_cartpole as d


def make_plots(results_dir, figures_dir):
    sweep = d.load_results(os.path.join(results_dir, "sweep_results.json"))
    arch = d.load_results(os.path.join(results_dir, "architecture_results.json"))
    if sweep:
        d.plot_sweep_heatmaps(sweep, figures_dir)
    if sweep or arch:
        d.plot_architecture_buffer(sweep, arch, figures_dir)
        d.write_summary_tables(sweep, arch, results_dir)
        print(f"Tables -> {results_dir}/summary_tables.md, figures -> {figures_dir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true"); ap.add_argument("--main", action="store_true")
    ap.add_argument("--sweep", action="store_true"); ap.add_argument("--arch", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (few episodes, 2x2 grid)")
    ap.add_argument("--episodes", type=int, default=d.SWEEP_EPISODES, help="episodes per sweep run")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--results-dir", default="results"); ap.add_argument("--figures-dir", default="figures")
    ap.add_argument("--no-resume", action="store_true", help="retrain everything, ignore cached results")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="stop starting new configs after this many seconds (re-run to resume)")
    a = ap.parse_args()
    if not any([a.all, a.main, a.sweep, a.arch, a.plots, a.quick]):
        ap.print_help(); return
    R, F, resume = a.results_dir, a.figures_dir, not a.no_resume
    hp, episodes = None, a.episodes
    if a.quick:
        episodes = 15
        hp = {"learning_rates": [1e-2, 1e-3], "hidden_dims": [32, 64], "buffer_sizes": [500, 10000]}
        d.BASE.update(hidden_dim=64)
        summary = d.run_main_experiment(R, F, episodes=20, random_episodes=5)
        print("main:", summary)
        a.sweep = a.arch = a.plots = True
    if a.main or a.all:
        print("main:", d.run_main_experiment(R, F))
    complete = True
    if a.sweep or a.all:
        _, c = d.hyperparameter_sweep(R, hp, episodes, a.seeds, resume, a.time_budget); complete &= c
    if a.arch or a.all:
        _, c = d.compare_architectures(R, episodes, a.seeds, resume, a.time_budget); complete &= c
    if a.plots or a.sweep or a.arch or a.all:
        make_plots(R, F)
    if not complete:
        print("PARTIAL: time budget reached - run the same command again to resume.")


if __name__ == "__main__":
    main()
