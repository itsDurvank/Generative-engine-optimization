from source_authority import calculate_source_authority_google
import pandas as pd
import json
import pandas as pd
from time import sleep

RANK_FREQ_FILE = "rank_frequency_summary.csv"
SENTIMENT_FILE = "brand_sentiment_analysis.json"

# weights
w1, w2, w3 = 0.5, 0.3, 0.2
# w1 is for RF value
# w3 is for Authority value

df_rank = pd.read_csv(RANK_FREQ_FILE)

with open(SENTIMENT_FILE, "r", encoding="utf-8") as f:
    sent_data = json.load(f)

sent_map = {}
for section in sent_data.values():
    for product, vals in section.items():
        sent_map[product.strip()] = vals["average_sentiment"]


authority_scores = {}

for product in df_rank["website_name"]:
    print(f"\n Calculating authority for {product} ...")
    try:
        df, score, authority_norm = calculate_source_authority_google(product)
        authority_scores[product] = authority_norm
        sleep(2)  # delay for API rate limits
    except Exception as e:
        print(f" Failed for {product}: {e}")
        authority_scores[product] = 0.0

merged = df_rank.copy()

# sentiment normalization
merged["sentiment_raw"] = merged["website_name"].map(sent_map)
merged["sentiment_norm"] = ((merged["sentiment_raw"] + 1) / 2).clip(0, 1)

# authority normalization
merged["authority_norm"] = merged["website_name"].map(authority_scores)

merged["visibility_score"] = 100 * (
    (w1 * merged["rank_freq_score_norm"]) +
    (w2 * merged["sentiment_norm"]) +
    (w3 * merged["authority_norm"])
) * merged["freq_ratio"]

# sort descending
merged = merged.sort_values(by="visibility_score", ascending=False).reset_index(drop=True)

print("\n=== FINAL VISIBILITY SCORES ===\n")
print(merged[[
    "website_name", "rank_freq_score_norm", "sentiment_norm",
    "authority_norm", "freq_ratio", "visibility_score"
]].to_string(index=False))

merged.to_csv("final_visibility_scores.csv", index=False)
print("\n Saved results to final_visibility_scores.csv")
