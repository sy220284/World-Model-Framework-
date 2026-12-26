"""Frozen learner evaluation. Independent action randomness, shared maps and peer."""

from ywm_childhood import experiment
import argparse
import json

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=80000)
    parser.add_argument("--training", type=int, default=24)
    parser.add_argument("--tests", type=int, default=20)
    print(
        json.dumps(experiment(**vars(parser.parse_args())), allow_nan=False, indent=2)
    )
