import json
from sentiments import SentimentAnalyzer

# 🏷 Choose brand dynamically
brand = input("Enter brand name to extract (e.g. Notion, Evernote, Microsoft OneNote): ").strip().lower()

# 📂 Load the LLM JSON file
with open("llm_responses.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# 🧠 Initialize Sentiment Analyzer
print("🔧 Loading sentiment model (please wait)...")
analyzer = SentimentAnalyzer()

# 📊 Collect descriptions + sentiment
descriptions_with_sentiment = []
count = 0

for query_block in data if isinstance(data, list) else [data]:
    for result in query_block.get("results", []):
        recs = result.get("response", {}).get("recommendations", [])
        for rec in recs:
            website_name = rec.get("website_name", "").strip().lower()
            website_desc = rec.get("website_description", "").strip()
            if brand in website_name and website_desc:
                sentiment_result = analyzer.analyze(website_desc)
                descriptions_with_sentiment.append({
                    "website_name": rec.get("website_name", "").strip(),
                    "website_description": website_desc,
                    "sentiment": sentiment_result["sentiment"],
                    "confidence": sentiment_result["confidence"],
                })
                count += 1

# 🧾 Save to a JSON file
output_file = f"{brand.replace(' ', '_')}_analyzed.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(descriptions_with_sentiment, f, indent=2, ensure_ascii=False)

print(f"\n✅ Extracted and analyzed {count} '{brand}' descriptions.")
print(f"📂 Results saved to: {output_file}")