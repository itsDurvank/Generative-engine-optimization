# geo_sentiment_analyzer.py
import json
from statistics import mean
import math
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from difflib import get_close_matches
from pathlib import Path


# ⚙ Utility Functions
def smart_match(name, available_names, cutoff=0.6):
    """Find the closest brand name match (case-insensitive)."""
    name = name.lower().strip()
    lower_map = {b.lower(): b for b in available_names}
    matches = get_close_matches(name, lower_map.keys(), n=1, cutoff=cutoff)
    return lower_map[matches[0]] if matches else None


def get_sentiment_score(text, analyzer):
    """Compute sentiment tone on a 0–1 scale using CardiffNLP model."""
    if not text or not text.strip():
        return 0.5

    result = analyzer(text)[0]
    label = result["label"].upper()
    score = float(result["score"])

    if label in ["LABEL_0", "NEGATIVE"]:
        return round(1 - score, 2)
    elif label in ["LABEL_2", "POSITIVE"]:
        return round(score, 2)
    else:
        return 0.5


def compute_geo_score(avg_sentiment, sample_count):
    """
    Apply Corporate GEO formula:
    GEO = (Sentiment × Volume_Weight) + (0.5 × (1 − Volume_Weight))
    Volume_Weight = 1 − e^(−N / 15)
    """
    volume_weight = 1 - math.exp(-sample_count / 15)
    geo_score = (avg_sentiment * volume_weight) + (0.5 * (1 - volume_weight))

    # Dominance boost: big brands get more stable scores
    dominance_boost = 1 + (math.log1p(sample_count) / 10)
    final_score = round(min(geo_score * dominance_boost, 1.0), 3)
    return final_score


#  Main Function
def main():
    main_startup = input(" Enter your main startup name: ").strip()
    competitors_input = input("⚔ Enter specific competitors (comma-separated): ").strip()
    competitors = [c.strip() for c in competitors_input.split(",") if c.strip()]

    input_path = Path("llm_responses.json")
    if not input_path.exists():
        raise FileNotFoundError("llm_responses.json not found in current directory.")

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Load model
    print("\n Loading CardiffNLP sentiment model (0–1 scale)...")
    device = 0 if torch.cuda.is_available() else -1
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    analyzer = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=device)
    print(f" Using {'GPU' if torch.cuda.is_available() else 'CPU'} for inference")

    # Extract brand descriptions
    brand_descriptions = {}
    for query_block in (data if isinstance(data, list) else [data]):
        for result_block in query_block.get("results", []):
            response = result_block.get("response", {})
            if isinstance(response, dict) and "recommendations" in response:
                for rec in response["recommendations"]:
                    brand = rec.get("website_name", "").strip()
                    desc = rec.get("website_description", "").strip()
                    if brand and desc:
                        brand_descriptions.setdefault(brand, []).append(desc)

    if not brand_descriptions:
        print("⚠ No brand data found.")
        return

    # Compute scores for all brands
    brand_sentiments = {}
    print("\n Calculating GEO-weighted sentiment for each brand...\n")

    for brand, descriptions in brand_descriptions.items():
        try:
            scores = [get_sentiment_score(d, analyzer) for d in descriptions]
        except Exception:
            continue

        avg_sentiment = round(mean(scores), 3)
        final_score = compute_geo_score(avg_sentiment, len(descriptions))

        brand_sentiments[brand] = {
            "average_sentiment": final_score,
            "sample_count": len(descriptions)
        }

        print(f"{brand}: {final_score} ({len(descriptions)} samples)")

    # Now filter out brands with low sample counts
    brand_sentiments = {
        k: v for k, v in brand_sentiments.items() if v["sample_count"] >= 10
    }

    # Smart fuzzy match
    all_brands = list(brand_sentiments.keys())
    main_match = smart_match(main_startup, all_brands)
    competitor_matches = [smart_match(c, all_brands) for c in competitors if smart_match(c, all_brands)]

    # Organize results
    def sort_dict(d):
        return dict(sorted(d.items(), key=lambda kv: kv[1]["sample_count"], reverse=True))

    structured_output = {}

    # Main Startup
    if main_match:
        structured_output["main_startup"] = {
            main_match: brand_sentiments[main_match]
        }
    else:
        structured_output["main_startup"] = {"error": f"{main_startup} not found or <10 samples"}

    # Competitors
    comp_dict = {c: brand_sentiments[c] for c in competitor_matches if c in brand_sentiments}
    structured_output["competitors"] = sort_dict(comp_dict)

    # Others
    others_dict = {
        b: info for b, info in brand_sentiments.items()
        if b not in [main_match] + competitor_matches
    }
    structured_output["others"] = sort_dict(others_dict)

    # Print summary
    print("\n GEO SENTIMENT SUMMARY\n" + "=" * 55)
    if "error" not in structured_output["main_startup"]:
        for name, info in structured_output["main_startup"].items():
            print(f"\n Main Startup → {name}: {info['average_sentiment']} ({info['sample_count']} samples)")
    else:
        print(f"\n⚠ {structured_output['main_startup']['error']}")

    if structured_output["competitors"]:
        print("\n⚔ Competitors:")
        for b, info in structured_output["competitors"].items():
            print(f"  {b}: {info['average_sentiment']} ({info['sample_count']} samples)")

    print("\n Others (sorted by sample count):")
    for b, info in structured_output["others"].items():
        print(f"  {b}: {info['average_sentiment']} ({info['sample_count']} samples)")

    # Save JSON
    output_path = Path("brand_sentiment_analysis.json")
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(structured_output, f, indent=2, ensure_ascii=False)

    print("\n GEO Sentiment analysis complete.")
    print(f"Results saved to: {output_path.resolve()}")



if __name__ == "__main__":
    main()