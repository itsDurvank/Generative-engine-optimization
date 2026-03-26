import pandas as pd


df = pd.read_csv("rank_normalized_summary.csv")


# freq_ratio = appearances / total attempts
df["freq_ratio"] = df["total_appearances"] / df["total_attempts"]

# Rank-Frequency score
df["rank_freq_score"] = df["avg_rank_norm"] * df["freq_ratio"]

# Optional: Normalize RF to 0–1 range across all products (not required but nice)
rf_min, rf_max = df["rank_freq_score"].min(), df["rank_freq_score"].max()
df["rank_freq_score_norm"] = (df["rank_freq_score"] - rf_min) / (rf_max - rf_min)

df = df.sort_values(by="rank_freq_score", ascending=False).reset_index(drop=True)

print("\n=== Rank-Frequency Weighted Scores ===\n")
print(df[["website_name", "total_attempts", "total_appearances", "avg_rank_norm",
          "freq_ratio", "rank_freq_score", "rank_freq_score_norm"]].to_string(index=False))

df.to_csv("rank_frequency_summary.csv", index=False)
print("\n Saved frequency-weighted scores to rank_frequency_summary.csv")
