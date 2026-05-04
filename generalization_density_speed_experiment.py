#!/usr/bin/env python3
import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_safety_metrics as eval_metrics

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
OUTPUT_CSV = ROOT / "ours_generalization_density_speed.csv"
OUTPUT_TEX = ROOT / "generalization_density_speed_table.tex"

SCENARIOS = [
    ("Low density / slow traffic", 0.3, (8.0, 10.0)),
    ("Low density / nominal traffic", 0.3, (11.0, 12.1)),
    ("Low density / fast traffic", 0.3, (13.0, 15.0)),
    ("Nominal density / slow traffic", 0.5, (8.0, 10.0)),
    ("Nominal density / nominal traffic", 0.5, (11.0, 12.1)),
    ("Nominal density / fast traffic", 0.5, (13.0, 15.0)),
    ("High density / slow traffic", 0.8, (8.0, 10.0)),
    ("High density / nominal traffic", 0.8, (11.0, 12.1)),
    ("High density / fast traffic", 0.8, (13.0, 15.0)),
]


def _patch_other_vehicle_speed(speed_range):
    from highway_env.vehicle.kinematics import Vehicle

    low, high = map(float, speed_range)

    def create_other_traffic(cls, road, speed=None, lane_from=None, lane_to=None, lane_id=None, spacing=1):
        _from = lane_from or road.np_random.choice(list(road.network.graph.keys()))
        _to = lane_to or road.np_random.choice(list(road.network.graph[_from].keys()))
        _id = lane_id if lane_id is not None else road.np_random.choice(len(road.network.graph[_from][_to]))
        lane = road.network.get_lane((_from, _to, _id))
        traffic_speed = float(road.np_random.uniform(low, high))
        default_spacing = 12 + traffic_speed
        offset = spacing * default_spacing * np.exp(-5 / 40 * len(road.network.graph[_from][_to]))
        x0 = np.max([lane.local_coordinates(v.position)[0] for v in road.vehicles]) if road.vehicles else 3 * offset
        x0 += offset * road.np_random.uniform(0.9, 1.1)
        return cls(road, lane.position(x0, 0), lane.heading_at(x0), traffic_speed)

    Vehicle.create_other_traffic = classmethod(create_other_traffic)


def _evaluate_ours_condition(label, density, speed_range, episodes):
    cfg = eval_metrics.METHODS["Ours"]
    method_dir = ROOT / cfg["folder"]
    env, agent = eval_metrics._load_agent(method_dir, cfg["kind"])
    _patch_other_vehicle_speed(speed_range)
    env.config["vehicles_density"] = float(density)

    rows = []
    for episode in range(episodes):
        obs = eval_metrics._reset(env)
        done = False
        rewards = []
        speeds = []
        road_excursion = False
        min_ttc = np.nan
        min_headway = np.nan
        steps = 0

        while not done:
            action = eval_metrics._select_hdqn_action(env, agent, obs)
            obs, reward, done, _ = eval_metrics._step(env, action)
            steps += 1
            rewards.append(float(reward))
            speeds.append(eval_metrics._forward_speed(env.vehicle))

            offroad, ttc, headway = eval_metrics._step_safety_metrics(env)
            road_excursion = road_excursion or offroad
            if np.isfinite(ttc):
                min_ttc = ttc if not np.isfinite(min_ttc) else min(min_ttc, ttc)
            if np.isfinite(headway):
                min_headway = headway if not np.isfinite(min_headway) else min(min_headway, headway)

        episode_length = int(getattr(env, "steps", steps))
        average_speed = float(np.mean(speeds)) if speeds else 0.0
        rows.append({
            "scenario": label,
            "traffic_density": float(density),
            "traffic_speed_min": float(speed_range[0]),
            "traffic_speed_max": float(speed_range[1]),
            "episode": episode,
            "episode_lengths": episode_length,
            "episode_rewards": float(np.sum(rewards)),
            "episode_trap": float(eval_metrics._call_env(env, "out_of_trap", 0.0)),
            "episode_average_speed": average_speed,
            "episode_distance": average_speed * episode_length,
            "episode_crash": float(eval_metrics._call_env(env, "reach_end_crash", 0.0)),
            "episode_road_excursion": float(road_excursion),
            "episode_min_ttc": min_ttc,
            "episode_min_headway": min_headway,
        })

    env.close()
    os.chdir(ROOT)
    return pd.DataFrame(rows)


def _format_mean_std(series, scale=1.0, precision=2):
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float) * scale
    if values.size == 0:
        return r"--"
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return rf"${float(np.mean(values)):.{precision}f} \pm {std:.{precision}f}$"


def build_latex_table(df):
    episode_count = int(df.groupby("scenario").size().min())
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Generalization testing results for Ours under varied traffic density and random background-vehicle speeds (mean $\pm$ std over {episode_count} episodes).}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c c c c}",
        r"\hline",
        r"Scenario &",
        r"\thead{Traffic\\Density} &",
        r"\thead{Random Vehicle\\Speed [m/s]} &",
        r"\thead{Accumulated\\Reward} &",
        r"\thead{Average\\Speed [m/s]} &",
        r"\thead{Travel\\Distance [m]} &",
        r"\thead{Success Rate\\(trap) [\%]} &",
        r"\thead{Road Excursion\\Rate [\%]} &",
        r"\thead{Minimum\\TTC [s]} &",
        r"\thead{Minimum\\Headway [m]} \\",
        r"\hline",
    ]

    for label, density, speed_range in SCENARIOS:
        sub = df[df["scenario"] == label]
        lines.append(
            " & ".join([
                label,
                f"{density:.1f}",
                f"[{speed_range[0]:.1f}, {speed_range[1]:.1f}]",
                _format_mean_std(sub["episode_rewards"]),
                _format_mean_std(sub["episode_average_speed"]),
                _format_mean_std(sub["episode_distance"]),
                _format_mean_std(sub["episode_trap"], scale=100.0, precision=0),
                _format_mean_std(sub["episode_road_excursion"], scale=100.0, precision=0),
                _format_mean_std(sub["episode_min_ttc"]),
                _format_mean_std(sub["episode_min_headway"]),
            ])
            + r" \\[4pt]"
        )

    lines.extend([
        r"\hline",
        r"\end{tabular}%",
        r"}",
        r"\label{tab:generalization_density_speed}",
        r"\end{table*}",
    ])
    table = "\n".join(lines)
    OUTPUT_TEX.write_text(table + "\n", encoding="utf-8")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--latex-only", action="store_true")
    args = parser.parse_args()

    if args.latex_only:
        df = pd.read_csv(OUTPUT_CSV)
    else:
        frames = []
        for label, density, speed_range in SCENARIOS:
            print(f"[RUN] {label}: density={density}, speed_range={speed_range}")
            frames.append(_evaluate_ours_condition(label, density, speed_range, args.episodes))
            pd.concat(frames, ignore_index=True).to_csv(OUTPUT_CSV, index=False)
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(OUTPUT_CSV, index=False)

    table = build_latex_table(df)
    print(table)
    print(f"\n[OK] wrote {OUTPUT_CSV.relative_to(ROOT)}")
    print(f"[OK] wrote {OUTPUT_TEX.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
