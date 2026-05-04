# analyze_stats_nocrash.py
import sys
import pandas as pd
import ast
import math

PATH = sys.argv[1] if len(sys.argv) > 1 else "stats3.csv"

def parse_reason_cell(cell):
    if pd.isna(cell): return []
    if isinstance(cell, list): return cell
    if isinstance(cell, str):
        s = cell.strip()
        if not s or s.lower() in ("nan", "none", "null"): return []
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
            try:
                obj = ast.literal_eval(s)
                if isinstance(obj, (list, tuple)): return list(obj)
            except Exception:
                pass
        return [s]
    return []

def get_col(df, name):
    return df[name] if name in df.columns else pd.Series(dtype="float64")

def mean_var(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return float("nan"), float("nan")
    if len(s) == 1:
        return float(s.iloc[0]), float("nan")  # sample var undefined for n=1
    return float(s.mean()), float(s.var(ddof=1))

def summarize(df, tag):
    n = len(df)
    if n == 0:
        print(f"\n[{tag}] empty subset")
        return

    # Numeric columns
    lengths = get_col(df, "episode_lengths")
    dists   = get_col(df, "episode_distance")
    rews    = get_col(df, "episode_rewards")
    speeds  = get_col(df, "episode_average_speed")
    traps   = get_col(df, "episode_trap").fillna(0).astype(float)  # 0/1

    # Means & Variances (sample variance, ddof=1)
    len_mean, len_var = mean_var(lengths)
    dist_mean, dist_var = mean_var(dists)
    rew_mean,  rew_var  = mean_var(rews)
    spd_mean,  spd_var  = mean_var(speeds)

    # Trap rate and variances
    p = float(traps.mean()) if len(traps) else float("nan")
    trap_var_per_episode = float(traps.var(ddof=1)) if len(traps) > 1 else (0.0 if len(traps)==1 else float("nan"))
    trap_rate_var = (p * (1 - p) / n) if (not math.isnan(p) and n > 0) else float("nan")

    print(f"\n[{tag}] Episodes: {n}")
    # Means
    print(f"[{tag}] Episode Length (mean): {len_mean:.2f}" if pd.notna(len_mean) else f"[{tag}] Episode Length (mean): N/A")
    print(f"[{tag}] Avg Distance: {dist_mean:.2f}"      if pd.notna(dist_mean) else f"[{tag}] Avg Distance: N/A")
    print(f"[{tag}] Avg Rewards: {rew_mean:.2f}"        if pd.notna(rew_mean)  else f"[{tag}] Avg Rewards: N/A")
    print(f"[{tag}] Avg Speed: {spd_mean:.2f}"          if pd.notna(spd_mean)  else f"[{tag}] Avg Speed: N/A")
    print(f"[{tag}] Trap Rate: {p:.2%}"                 if pd.notna(p)         else f"[{tag}] Trap Rate: N/A")

    # Variances
    print(f"[{tag}] Episode Length VAR: {len_var:.4f}"  if pd.notna(len_var)    else f"[{tag}] Episode Length VAR: N/A")
    print(f"[{tag}] Distance VAR: {dist_var:.4f}"       if pd.notna(dist_var)   else f"[{tag}] Distance VAR: N/A")
    print(f"[{tag}] Rewards VAR: {rew_var:.4f}"         if pd.notna(rew_var)    else f"[{tag}] Rewards VAR: N/A")
    print(f"[{tag}] Speed VAR: {spd_var:.4f}"           if pd.notna(spd_var)    else f"[{tag}] Speed VAR: N/A")
    print(f"[{tag}] Trap VAR (per-episode): {trap_var_per_episode:.6f}" if pd.notna(trap_var_per_episode) else f"[{tag}] Trap VAR (per-episode): N/A")
    print(f"[{tag}] Trap Rate VAR (of mean): {trap_rate_var:.6f}"       if pd.notna(trap_rate_var)       else f"[{tag}] Trap Rate VAR (of mean): N/A")

def main():
    df = pd.read_csv(PATH)
    if len(df) == 0:
        print(f"Empty {PATH} — nothing to summarize.")
        return

    # Crash overview
    crash_series = get_col(df, "episode_crash").fillna(0).astype(float)
    crash_rate = crash_series.sum() / len(df)
    print(f"Crash Rate (overall): {crash_rate:.2%}")

    if "epiode_crash_reason" in df.columns and crash_series.sum() > 0:
        reasons = df.loc[crash_series > 0, "epiode_crash_reason"].apply(parse_reason_cell).explode()
        reasons = reasons[reasons.notna() & (reasons != "")]
        if len(reasons):
            counts = reasons.value_counts()
            total = counts.sum()
            print("\nCrash Reasons and Rates (on crashed episodes):")
            for reason, cnt in counts.items():
                print(f"{reason}: {cnt/total:.2%}")
        else:
            print("\nCrash Reasons and Rates: (no reasons recorded)")
    else:
        print("\nCrash Reasons and Rates: (no crashes)")

    # Subsets
    df_nc = df[crash_series == 0].copy()
    summarize(df,   "Overall")
    summarize(df_nc, "No-Crash")

if __name__ == "__main__":
    main()
