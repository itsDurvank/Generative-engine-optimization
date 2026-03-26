import os
import re

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

OPENPAGERANK_API_KEY = os.getenv("OPENPAGERANK_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
PRODUCT_NAME = os.getenv("PRODUCT_NAME", "ProdigalAI")


def _validate_api_keys():
    missing = [
        name
        for name, value in {
            "SERPAPI_API_KEY": SERPAPI_API_KEY,
            "OPENPAGERANK_API_KEY": OPENPAGERANK_API_KEY,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError(
            "Missing required environment variables: "
            + ", ".join(missing)
            + ". Add them to your .env file."
        )

# --- HELPER: Extract domain from URL ---
def extract_domain(url):
    match = re.search(r"https?://([^/]+)/", url)
    return match.group(1).replace("www.", "") if match else url

# --- GOOGLE CUSTOM SEARCH ---
def get_mentions_google(product_name,):
    _validate_api_keys()
    url = "https://serpapi.com/search.json"
    params = {
        "engine": "google",
        "q": product_name,
        "num": 20,
        "api_key": SERPAPI_API_KEY
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        results = data.get("organic_results", [])
        if not results:
            print("No organic results found for this query.")
        links = [item["link"] for item in results if "link" in item]
        return links
    except Exception as e:
        print("SerpApi error:", e)
        if 'response' in locals():
            print("Response content:", response.text)
        return []

# --- OPENPAGERANK AUTHORITY ---
def get_domain_authority(domain):
    _validate_api_keys()
    try:
        url = f"https://openpagerank.com/api/v1.0/getPageRank?domains[]={domain}"
        headers = {"API-OPR": OPENPAGERANK_API_KEY}
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json().get("response", [])
        if data and "page_rank_integer" in data[0]:
            return data[0]["page_rank_integer"]
    except Exception as e:
        print(f" Failed to get authority for {domain}: {e}")
    return None

# --- MAIN PIPELINE ---
def calculate_source_authority_google(product_name):
    mentions = get_mentions_google(product_name)
    if not mentions:
        print("No mentions found. Try another product name or check your SerpApi key.")
        return pd.DataFrame(), 0, 0.0

    domains = [extract_domain(url) for url in mentions]
    unique_domains = list(set(domains))
    domain_data = []

    print(f"Found {len(unique_domains)} unique domains mentioning {product_name}")

    for domain in unique_domains:
        da = get_domain_authority(domain)
        domain_data.append({
            "Domain": domain,
            "Authority": da,
            "Mentions": domains.count(domain)
        })
        print(f"  • {domain}: Authority={da}, Mentions={domains.count(domain)}")

    if not domain_data:
        print("No domain authority data could be fetched.")
        return pd.DataFrame(), 0, 0.0

    df = pd.DataFrame(domain_data)
    df["Authority"] = df["Authority"].fillna(0)
    df["Weighted"] = df["Authority"] * df["Mentions"]
    score = round(df["Weighted"].sum() / df["Mentions"].sum(), 3)
    authority_norm = round(score / 100, 3)
    authority_norm = max(0, min(1, authority_norm))

    return df, score, authority_norm

# --- RUN ---
if __name__ == "__main__":
    df, score, authority_norm = calculate_source_authority_google(PRODUCT_NAME)
    if not df.empty:
        print("\nDomain Breakdown:")
        print(df.sort_values(by="Authority", ascending=False))
        print("\nSource Authority Score:", score)
        print("Normalized Authority Score (0-1):", authority_norm)
    else:
        print("No data to display.")
