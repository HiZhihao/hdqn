#!/usr/bin/env python3
import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
METHODS = {
    "DQN": {"folder": "DQN", "kind": "dqn", "label": "DQN"},
    "Dueling DQN": {"folder": "dueling", "kind": "dqn", "label": "Dueling DQN"},
    "Double DQN": {"folder": "double", "kind": "dqn", "label": "Double DQN"},
    "h-DQN": {"folder": "h-DQN", "kind": "hdqn", "label": r"h\mbox{-}DQN"},
    "HIRO": {"folder": "HIRO", "kind": "hdqn", "label": "HIRO"},
    "w/o Critic": {"folder": "withoutcritic", "kind": "hdqn", "label": "w/o Critic"},
    "Ours": {"folder": "ours", "kind": "hdqn", "label": r"\textbf{Ours}"},
}
ORDER = ["DQN", "Dueling DQN", "Double DQN", "h-DQN", "HIRO", "w/o Critic", "Ours"]


def _method_config(method_name):
    try:
        return METHODS[method_name]
    except KeyError as exc:
        names = ", ".join(ORDER)
        raise SystemExit(f"Unknown method {method_name!r}. Expected one of: {names}") from exc


def _as_int(value):
    arr = np.asarray(value).reshape(-1)
    return int(arr[0])


def _reset(env):
    out = env.reset()
    return out[0] if isinstance(out, tuple) else out


def _step(env, action):
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, reward, bool(terminated or truncated), info
    return out


def _forward_speed(vehicle):
    speed = float(getattr(vehicle, "speed", 0.0))
    heading = float(getattr(vehicle, "heading", 0.0))
    return speed * math.cos(heading)


def _call_env(env, name, default):
    value = getattr(env, name, None)
    if value is None:
        return default
    try:
        return value() if callable(value) else value
    except Exception:
        return default


def _step_safety_metrics(env):
    ego = getattr(env, "vehicle", None)
    road = getattr(env, "road", None)
    if ego is None or road is None:
        return False, np.nan, np.nan

    road_excursion = not bool(getattr(ego, "on_road", True))
    front_vehicle = None
    try:
        front_vehicle, _ = road.neighbour_vehicles(ego, ego.lane_index)
    except Exception:
        front_vehicle = None

    if front_vehicle is None:
        return road_excursion, np.nan, np.nan

    try:
        center_distance = float(ego.lane_distance_to(front_vehicle))
    except Exception:
        return road_excursion, np.nan, np.nan

    if not np.isfinite(center_distance) or center_distance < 0:
        return road_excursion, np.nan, np.nan

    ego_length = float(getattr(ego, "LENGTH", 0.0))
    front_length = float(getattr(front_vehicle, "LENGTH", 0.0))
    headway = max(center_distance - 0.5 * (ego_length + front_length), 0.0)

    closing_speed = _forward_speed(ego) - _forward_speed(front_vehicle)
    ttc = headway / closing_speed if closing_speed > 1e-9 else np.nan
    return road_excursion, ttc, headway


def _load_agent(method_dir, kind):
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    scripts_dir = method_dir / "highway-env" / "scripts"
    sys.path.insert(0, str(scripts_dir))
    os.chdir(method_dir)

    import gym
    import torch
    import torch.optim as optim
    import highway_env  # noqa: F401

    original_torch_load = torch.load

    def torch_load_cpu(*args, **kwargs):
        kwargs.setdefault("map_location", torch.device("cpu"))
        return original_torch_load(*args, **kwargs)

    torch.load = torch_load_cpu

    env = gym.make("highway-fast-v0")
    if kind == "dqn":
        from dqnmodel import DQN, OptimizerSpec

        optimizer_spec = OptimizerSpec(
            constructor=optim.Adam,
            kwargs=dict(lr=2.5e-4),
        )
        agent = DQN(
            env=env,
            optimizer_spec=optimizer_spec,
            replay_memory_size=100000,
            batch_size=64,
        )
        agent.load()
    else:
        from agents.hdqn_mdp import hDQN, OptimizerSpec

        optimizer_spec = OptimizerSpec(
            constructor=optim.Adam,
            kwargs=dict(lr=5e-4),
        )
        agent = hDQN(
            env=env,
            optimizer_spec=optimizer_spec,
            replay_memory_size=50000,
            batch_size=64,
        )
        agent.load2()

    return env, agent


def _select_dqn_action(env, agent, obs):
    obs = obs.reshape(-1)
    joint_state = np.concatenate([obs, [env.lat_center()], [env.vehicle.on_road]])
    return _as_int(agent.select_action(joint_state, 0))


def _select_hdqn_action(env, agent, obs):
    obs = obs.reshape(-1)
    goal = _as_int(agent.select_goal(obs, 0))
    goal_decoded = agent.env.action_type.GOALS_ALL[goal]
    env.set_goal(goal_decoded)
    desired_goal_dim = int(getattr(agent, "state_goal_features", obs.size) - obs.size)
    if desired_goal_dim == 2 and hasattr(env, "goal_diff"):
        goal_features = np.asarray(env.goal_diff(), dtype=np.float32).reshape(-1)
    else:
        goal_features = np.asarray(env.addicitional_obs(), dtype=np.float32).reshape(-1)

    if goal_features.size > desired_goal_dim:
        goal_features = goal_features[:desired_goal_dim]
    elif goal_features.size < desired_goal_dim:
        goal_features = np.pad(goal_features, (0, desired_goal_dim - goal_features.size))

    joint_state_goal = np.concatenate([obs, goal_features])
    return _as_int(agent.select_action(joint_state_goal, 0))


def evaluate_method(method_name, episodes):
    cfg = _method_config(method_name)
    method_dir = ROOT / cfg["folder"]
    env, agent = _load_agent(method_dir, cfg["kind"])
    rows = []

    for episode in range(episodes):
        obs = _reset(env)
        done = False
        rewards = []
        speeds = []
        road_excursion = False
        min_ttc = np.nan
        min_headway = np.nan
        steps = 0

        while not done:
            if cfg["kind"] == "dqn":
                action = _select_dqn_action(env, agent, obs)
            else:
                action = _select_hdqn_action(env, agent, obs)

            obs, reward, done, _ = _step(env, action)
            steps += 1
            rewards.append(float(reward))
            speeds.append(_forward_speed(env.vehicle))

            offroad, ttc, headway = _step_safety_metrics(env)
            road_excursion = road_excursion or offroad
            if np.isfinite(ttc):
                min_ttc = ttc if not np.isfinite(min_ttc) else min(min_ttc, ttc)
            if np.isfinite(headway):
                min_headway = headway if not np.isfinite(min_headway) else min(min_headway, headway)

        episode_length = int(getattr(env, "steps", steps))
        average_speed = float(np.mean(speeds)) if speeds else 0.0
        rows.append({
            "episode_lengths": episode_length,
            "episode_rewards": float(np.sum(rewards)),
            "episode_trap": float(_call_env(env, "out_of_trap", 0.0)),
            "epiode_crash_reason": str(_call_env(env, "crash_reason", "Unknown")),
            "episode_average_speed": average_speed,
            "episode_distance": average_speed * episode_length,
            "episode_crash": float(_call_env(env, "reach_end_crash", 0.0)),
            "episode_road_excursion": float(road_excursion),
            "episode_min_ttc": min_ttc,
            "episode_min_headway": min_headway,
        })

    env.close()
    df = pd.DataFrame(rows)
    output_path = method_dir / "stats2.csv"
    df.to_csv(output_path, index=False)
    print(f"[OK] {method_name}: wrote {output_path.relative_to(ROOT)} ({len(df)} episodes)")


def _format_mean_std(series, scale=1.0, precision=2, bold=False):
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float) * scale
    if values.size == 0:
        text = r"--"
    else:
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        text = f"{mean:.{precision}f} \\pm {std:.{precision}f}"
    if bold and text != r"--":
        return rf"$\mathbf{{{text}}}$"
    return rf"${text}$" if text != r"--" else text


def build_latex_table():
    rows = []
    for method_name in ORDER:
        cfg = _method_config(method_name)
        df = pd.read_csv(ROOT / cfg["folder"] / "stats2.csv")
        bold = method_name == "Ours"
        rows.append([
            cfg["label"],
            _format_mean_std(df["episode_rewards"], bold=bold),
            _format_mean_std(df["episode_average_speed"], bold=bold),
            _format_mean_std(df["episode_distance"], bold=bold),
            _format_mean_std(df["episode_trap"], scale=100.0, precision=0, bold=bold),
            _format_mean_std(df["episode_road_excursion"], scale=100.0, precision=0, bold=bold),
            _format_mean_std(df["episode_min_ttc"], bold=bold),
            _format_mean_std(df["episode_min_headway"], bold=bold),
        ])

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Testing result comparison (mean $\pm$ std).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c c}",
        r"\hline",
        r"Method &",
        r"\thead{Accumulated\\Reward} &",
        r"\thead{Average\\Speed [m/s]} &",
        r"\thead{Travel\\Distance [m]} &",
        r"\thead{Success Rate\\(trap) [\%]} &",
        r"\thead{Road Excursion\\Rate [\%]} &",
        r"\thead{Minimum\\TTC [s]} &",
        r"\thead{Minimum\\Headway [m]} \\",
        r"\hline",
    ]
    for i, row in enumerate(rows):
        lines.append(" & ".join(row) + r" \\[5pt]")
        if i == 2:
            lines.append(r"\hdashline")
    lines.extend([
        r"\hline",
        r"\end{tabular}%",
        r"}",
        r"\label{tab:result_comparison}",
        r"\end{table*}",
    ])
    table = "\n".join(lines)
    output_path = ROOT / "updated_result_comparison_table.tex"
    output_path.write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\n[OK] wrote {output_path.relative_to(ROOT)}")


def run_all(episodes):
    for method_name in ORDER:
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--method", method_name, "--episodes", str(episodes)],
            cwd=ROOT,
            check=True,
        )
    build_latex_table()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=ORDER)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--latex", action="store_true")
    args = parser.parse_args()

    if args.all:
        run_all(args.episodes)
    elif args.method:
        evaluate_method(args.method, args.episodes)
    elif args.latex:
        build_latex_table()
    else:
        parser.error("Use --all, --method METHOD, or --latex.")


if __name__ == "__main__":
    main()
