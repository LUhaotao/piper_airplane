"""Minimal evaluator for the Piper airplane extraction task.

This script starts Isaac Lab, loads a student solution file, creates the Piper
airplane environment, runs ``solve_piper_airplane(env)``, and checks whether the
airplane was pulled out of the cabinet.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SOLUTION_PATH = SCRIPT_DIR / "piper_airplane_solution.py"

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the evaluator."""

    parser = argparse.ArgumentParser(description="Evaluate Piper airplane extraction solution.")
    parser.add_argument("--episodes", type=int, default=1, help="Number of evaluation episodes.")
    parser.add_argument("--seed", type=int, default=2810, help="Base random seed.")
    parser.add_argument("--max_episode_steps", type=int, default=2500, help="Maximum allowed sim steps per episode.")
    parser.add_argument("--solution", type=Path, default=DEFAULT_SOLUTION_PATH, help="Path to a student solution .py file.")
    parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable Fabric USD I/O.")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()

# Isaac Lab requires the simulation app to be launched before importing task code.
args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))

from airplane_environment import make_piper_airplane_env  # noqa: E402


def load_solution(solution_path: Path):
    """Load ``solve_piper_airplane`` from a Python solution file."""

    path = solution_path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Solution file not found: {path}")

    spec = importlib.util.spec_from_file_location("student_solution", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to import solution file: {path}")

    # Import the solution as an isolated module named ``student_solution``.
    module = importlib.util.module_from_spec(spec)
    sys.modules["student_solution"] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "solve_piper_airplane"):
        raise AttributeError(f"{path} must define solve_piper_airplane(env)")
    return module.solve_piper_airplane, path


def evaluate_piper_airplane(
    solution_fn,
    env_kwargs: dict | None = None,
) -> None:
    """Run one student solution and print a simple pass/fail result."""

    env_kwargs = {} if env_kwargs is None else dict(env_kwargs)
    env = make_piper_airplane_env(**env_kwargs)
    env.reset()

    # Student code controls the robot through the public APIs on ``env``.
    solution_fn(env)

    # Success is intentionally simple: the airplane must move out of the cabinet
    # far enough along the world x-axis.
    end_airplane_position = env.get_airplane_position()
    if end_airplane_position[0] < 0.43:
        print("The airplane has been taken out of the cabinet. Result: success!")
    else:
        print("The airplane was not successfully pulled out of the cabinet. Result: fail!")

    env.close()


def main() -> None:
    """Load the requested solution and run the evaluator."""

    solution_fn, solution_path = load_solution(args_cli.solution)
    print(f"[evaluate_piper_airplane] Solution file: {solution_path}", flush=True)

    evaluate_piper_airplane(
        solution_fn,
    )


if __name__ == "__main__":
    main()
    simulation_app.close()

