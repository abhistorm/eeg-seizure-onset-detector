"""CLI entry point: python -m eeg_seizure [--seed N] [--no-plots]"""
import argparse

from .pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the synthetic EEG seizure onset detector.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run_experiment(seed=args.seed, make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
