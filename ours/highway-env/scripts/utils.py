import pandas as pd
stats_df = pd.read_csv('stats2.csv')

# Calculate the crash rate
total_episodes = len(stats_df)
crash_rate = stats_df['episode_crash'].sum() / total_episodes

# Calculate the crash reasons
crash_reason_counts = stats_df['epiode_crash_reason'].explode().value_counts()
total_crashes = crash_reason_counts.sum()

crash_reason_rates = crash_reason_counts / total_crashes

# Calculate the episode trap rate
episode_trap_rate = stats_df['episode_trap'].sum() / total_episodes
average_episode_distance = stats_df['episode_distance'].mean()
average_episode_rewards = stats_df['episode_rewards'].mean()
episode_average_speed= stats_df['episode_average_speed'].mean()
# Print the results
print(f"Crash Rate: {crash_rate:.2%}")
print("\nCrash Reasons and Rates:")
for reason, rate in crash_reason_rates.items():
    print(f"{reason}: {rate:.2%}")

print(f"\nEpisode Trap Rate: {episode_trap_rate:.2%}")
print(f"Average Episode Distance: {average_episode_distance:.2f}")
print(f"Average Episode Rewards: {average_episode_rewards:.2f}")
print(f"Average Episode speed: {episode_average_speed:.2f}")