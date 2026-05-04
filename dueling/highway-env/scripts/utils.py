# analyze_stats_nocrash.py
import sys
import pandas as pd
import ast

PATH = sys.argv[1] if len(sys.argv) > 1 else "stats2.csv"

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

def summarize(df, tag):
    n = len(df)
    if n == 0:
        print(f"\n[{tag}] empty subset")
        return
    trap_series = get_col(df, "episode_trap").fillna(0).astype(float)
    avg_dist = get_col(df, "episode_distance").astype(float).mean()
    avg_rew  = get_col(df, "episode_rewards").astype(float).mean()
    avg_spd  = get_col(df, "episode_average_speed").astype(float).mean()
    trap_rate = trap_series.sum() / n if len(trap_series) else float("nan")

    print(f"\n[{tag}] Episodes: {n}")
    print(f"[{tag}] Episode Trap Rate: {trap_rate:.2%}" if pd.notna(trap_rate) else f"[{tag}] Episode Trap Rate: N/A")
    print(f"[{tag}] Average Episode Distance: {avg_dist:.2f}" if pd.notna(avg_dist) else f"[{tag}] Average Episode Distance: N/A")
    print(f"[{tag}] Average Episode Rewards: {avg_rew:.2f}" if pd.notna(avg_rew) else f"[{tag}] Average Episode Rewards: N/A")
    print(f"[{tag}] Average Episode speed: {avg_spd:.2f}" if pd.notna(avg_spd) else f"[{tag}] Average Episode speed: N/A")

def main():
    df = pd.read_csv(PATH)
    if len(df) == 0:
        print(f"Empty {PATH} — nothing to summarize.")
        return

    # --- 总体 crash 统计 ---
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

    # --- 仅保留未撞车的子集（你要的“过滤掉 crash”）---
    df_nc = df[crash_series == 0].copy()
    summarize(df, "Overall")      # 全量
    summarize(df_nc, "No-Crash")  # 过滤后

if __name__ == "__main__":
    main()
