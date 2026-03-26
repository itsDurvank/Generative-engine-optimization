import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

JSON_FILE = Path("llm_responses.json")


def load_attempts(data):
    attempts = []
    all_products = set()

    for query_entry in data:
        for result in query_entry.get("results", []):
            response = result.get("response", {})
            if not isinstance(response, dict):
                continue

            recommendations = response.get("recommendations", [])
            cleaned_recommendations = []
            for rec in recommendations:
                name = rec.get("website_name", "").strip()
                rank = rec.get("rank")
                if not name or not isinstance(rank, int):
                    continue

                cleaned_recommendations.append({"website_name": name, "rank": rank})
                all_products.add(name)

            if cleaned_recommendations:
                attempts.append(cleaned_recommendations)

    return attempts, all_products


def build_summary(attempts, all_products):
    product_stats = defaultdict(lambda: {
        "total_appearances": 0,
        "rank_counts": defaultdict(int),
        "total_attempts": 0,
        "missing_attempts": 0,
        "all_ranks": [],
        "all_rank_norms": [],
    })

    for recommendations in attempts:
        max_rank = max(rec["rank"] for rec in recommendations)
        mentioned = {rec["website_name"] for rec in recommendations}

        for product in all_products:
            product_stats[product]["total_attempts"] += 1
            if product not in mentioned:
                product_stats[product]["missing_attempts"] += 1
                product_stats[product]["all_ranks"].append(max_rank + 1)
                product_stats[product]["all_rank_norms"].append(0.0)

        for rec in recommendations:
            name = rec["website_name"]
            rank = rec["rank"]
            norm_score = (max_rank + 1 - rank) / max_rank

            product_stats[name]["total_appearances"] += 1
            product_stats[name]["rank_counts"][rank] += 1
            product_stats[name]["all_ranks"].append(rank)
            product_stats[name]["all_rank_norms"].append(norm_score)

    rows = []
    for product, stats in product_stats.items():
        ranks = stats["all_ranks"]
        norms = stats["all_rank_norms"]

        avg_rank = sum(ranks) / len(ranks) if ranks else None
        avg_rank_norm = sum(norms) / len(norms) if norms else None

        rows.append({
            "website_name": product,
            "total_attempts": stats["total_attempts"],
            "total_appearances": stats["total_appearances"],
            "missing_attempts": stats["missing_attempts"],
            "avg_rank": round(avg_rank, 2) if avg_rank is not None else None,
            "avg_rank_norm": round(avg_rank_norm, 4) if avg_rank_norm is not None else None,
            "rank_counts": dict(stats["rank_counts"]),
        })

    return pd.DataFrame(rows).sort_values(by="avg_rank_norm", ascending=False).reset_index(drop=True)


def main():
    with JSON_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    attempts, all_products = load_attempts(data)
    df = build_summary(attempts, all_products)

    print("\n=== Rank Normalization Summary ===\n")
    print(df.to_string(index=False))

    output_file = Path("rank_normalized_summary.csv")
    df.to_csv(output_file, index=False)
    print(f"\nSaved normalized rank summary to {output_file}")


if __name__ == "__main__":
    main()
