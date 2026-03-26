import os
import json
import time
import requests
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai as genai

# ================= LOAD ENVIRONMENT VARIABLES =================
load_dotenv()

# ================= INITIALIZE API CLIENTS =================
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# ================= PROMPT TEMPLATES =================
PROMPT_TEMPLATE = """
You are an expert recommender system. You are an Excellent critical system you donot do any sugar coating of the judgement. You will suggest websites based on user queries and rank them by priority out of the websites you suggested.
Given a user question, respond ONLY in VALID JSON format.

For each website you recommend, include:
- website_name
- website_description
- sentiment_value (accurate judgement without any sugar coating on the scale of -1 to 1 (-1 being very negative, 0 neutral, 1 very positive) upto two decimal places)
- rank (1 being highest)

Example:
{{
  "recommendations": [
    {{"website_name": "Notion", "website_description": "An all-in-one workspace for notes.","sentiment_value":0.56 , "rank": 1}}
  ]}}

User query: {query}
"""

SUBQUERY_PROMPT = """
You are an intelligent prompt expander.
Given a user question belongs to a certain startup, make sure you analyze the startup and generate queries that are most likely to be asked by the user  , generate 4 different but related sub-queries that explore the same topic in varied, practical, or deeper ways.
Respond ONLY in VALID JSON format as shown below:

Example:
{{
"sub_queries": [
    "Best free AI tools for startups",
    "AI tools for project management",
    "Top-rated AI productivity apps",
    "AI automation tools for small businesses"]}} 

User question: {question}
"""

# ================== MODEL QUERY FUNCTIONS ==================

def query_openai(prompt: str):
    """Query OpenAI GPT-4o-mini"""
    try:
        completion = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"OpenAI error: {e}"

def query_gemini(prompt: str):
    """Query Gemini 2.5 Flash"""
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Gemini error: {e}"

def query_openrouter(prompt: str):
    """Query OpenRouter model (optional third model)"""
    try:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }

        data = {
            "model": "nvidia/nemotron-nano-12b-v2-vl:free",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
        }

        response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data)
        result = response.json()

        if "choices" in result and len(result["choices"]) > 0:
            return result["choices"][0]["message"]["content"]
        else:
            return json.dumps(result, indent=2)

    except Exception as e:
        return f"OpenRouter error: {e}"

# ================== HELPERS ==================

def parse_json_safe(text):
    """Try to extract and load JSON safely from LLM response"""
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        json_text = text[start:end]
        return json.loads(json_text)
    except Exception:
        return {"error": "Invalid JSON", "raw_text": text}

# ================== SUBQUERY GENERATION ==================

def gpt_subqueries(question: str):
    """Use GPT (OpenAI) to create 4 subqueries"""
    prompt = SUBQUERY_PROMPT.format(question=question)
    response_text = query_openai(prompt)
    parsed = parse_json_safe(response_text)
    if "sub_queries" in parsed:
        return parsed["sub_queries"]
    else:
        return [f"Error: Could not parse GPT subqueries for '{question}'"]

def gemini_subqueries(question: str):
    """Use Gemini to create 4 subqueries"""
    prompt = SUBQUERY_PROMPT.format(question=question)
    response_text = query_gemini(prompt)
    parsed = parse_json_safe(response_text)
    if "sub_queries" in parsed:
        return parsed["sub_queries"]
    else:
        return [f"Error: Could not parse Gemini subqueries for '{question}'"]
def openrouter_subqueries(question: str):
    """Use OpenRouter to create 4 subqueries"""
    prompt = SUBQUERY_PROMPT.format(question=question)
    response_text = query_openrouter(prompt)
    parsed = parse_json_safe(response_text)
    if "sub_queries" in parsed:
        return parsed["sub_queries"]
    else:
        return [f"Error: Could not parse OpenRouter subqueries for '{question}'"]

# ================== RESPONSE AGGREGATION ==================

def aggregate_responses(query, models, repetitions=3):
    """Ask multiple models for ranked website recommendations"""
    results = []
    for model_name in models:
        for i in range(repetitions):
            prompt = PROMPT_TEMPLATE.format(query=query)
            print(f"\n🔹 Querying {model_name} (attempt {i+1})...")
            if model_name == "openai":
                response_text = query_openai(prompt)
            elif model_name == "gemini":
                response_text = query_gemini(prompt)
            elif model_name == "openrouter":
                response_text = query_openrouter(prompt)
            else:
                continue

            parsed = parse_json_safe(response_text)
            results.append({
                "model": model_name,
                "attempt": i + 1,
                "response": parsed
            })
            time.sleep(1)  # prevent rate-limit hits
    return results

# ================== MAIN EXECUTION ==================

if __name__ == "__main__":
    print("Enter your main questions (comma-separated):")
    user_input = input("> ").strip()
    user_queries = [q.strip() for q in user_input.split(",") if q.strip()]

    all_data = []
    all_queries=[]
    all_queries.extend(user_queries)

    for query in user_queries:
        print(f"\n🚀 Processing main query: '{query}'")

        # Step 1: Generate subqueries
        all_queries.extend(gpt_subqueries(query))
        all_queries.extend(gemini_subqueries(query))
        all_queries.extend(openrouter_subqueries(query))

    for query in all_queries:
            data = {
                "query": query,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "results": aggregate_responses(query, models=["openai", "gemini", "openrouter"])
            }
            all_data.append(data)

    # Step 5: Save all results
    output_file = "llm_responses.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)

    print(f"\n✅ All results saved to {output_file}")
