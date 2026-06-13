from flask import Flask, render_template, request, jsonify
import pandas as pd
import sqlite3
import json
import re
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from data import get_dataframe

app = Flask(__name__)
DB = "recipe_history.db"

# ── DB setup ──────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS search_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT NOT NULL,
            results_count INTEGER,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_search(query, count):
    conn = sqlite3.connect(DB)
    conn.execute("INSERT INTO search_history (query, results_count, timestamp) VALUES (?,?,?)",
                 (query, count, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    conn.close()

def get_history(limit=20):
    conn = sqlite3.connect(DB)
    rows = conn.execute(
        "SELECT query, results_count, timestamp FROM search_history ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [{"query": r[0], "count": r[1], "timestamp": r[2]} for r in rows]

def get_popular_ingredients(limit=8):
    conn = sqlite3.connect(DB)
    rows = conn.execute(
        "SELECT query FROM search_history ORDER BY id DESC LIMIT 100"
    ).fetchall()
    conn.close()
    ingredient_freq = {}
    for row in rows:
        for ing in [i.strip().lower() for i in row[0].split(",") if i.strip()]:
            ingredient_freq[ing] = ingredient_freq.get(ing, 0) + 1
    return sorted(ingredient_freq.items(), key=lambda x: -x[1])[:limit]

# ── ML Engine ─────────────────────────────────────────────
df = get_dataframe()

def clean_ingredients(text):
    return re.sub(r'[^a-z ,]', '', text.lower())

df["clean_ingredients"] = df["ingredients"].apply(clean_ingredients)

vectorizer = TfidfVectorizer(tokenizer=lambda x: [t.strip() for t in x.split(",")], lowercase=True)
tfidf_matrix = vectorizer.fit_transform(df["clean_ingredients"])

def get_recommendations(user_ingredients_raw, category=None, top_n=8):
    user_ingredients = [i.strip().lower() for i in user_ingredients_raw.split(",") if i.strip()]
    if not user_ingredients:
        return []

    user_str = ", ".join(user_ingredients)
    user_vec = vectorizer.transform([user_str])
    scores = cosine_similarity(user_vec, tfidf_matrix).flatten()

    results = []
    for idx, score in enumerate(scores):
        if score < 0.01:
            continue
        row = df.iloc[idx]
        if category and category.lower() != "all" and row["category"].lower() != category.lower():
            continue

        recipe_ings = set(i.strip().lower() for i in row["ingredients"].split(","))
        user_set = set(user_ingredients)
        matched = recipe_ings & user_set
        missing = recipe_ings - user_set

        match_pct = round((len(matched) / len(recipe_ings)) * 100) if recipe_ings else 0

        results.append({
            "id": int(row["id"]),
            "name": row["name"],
            "category": row["category"],
            "cuisine": row["cuisine"],
            "cooking_time": int(row["cooking_time"]),
            "calories": int(row["calories"]),
            "ingredients": row["ingredients"],
            "instructions": row.get("instructions", ""),
            "matched_ingredients": sorted(matched),
            "missing_ingredients": sorted(missing),
            "match_pct": match_pct,
            "similarity_score": round(float(score) * 100, 1)
        })

    results.sort(key=lambda x: (-x["match_pct"], -x["similarity_score"]))
    return results[:top_n]

# ── Routes ────────────────────────────────────────────────
@app.route("/")
def index():
    stats = {
        "total_recipes": len(df),
        "categories": df["category"].value_counts().to_dict(),
        "cuisines": df["cuisine"].nunique()
    }
    history = get_history(5)
    popular = get_popular_ingredients(8)
    return render_template("index.html", stats=stats, history=history, popular=popular)

@app.route("/search", methods=["POST"])
def search():
    data = request.get_json()
    query = data.get("ingredients", "")
    category = data.get("category", "all")

    if not query.strip():
        return jsonify({"error": "Please enter at least one ingredient", "results": []})

    results = get_recommendations(query, category)
    save_search(query, len(results))

    return jsonify({
        "results": results,
        "query": query,
        "count": len(results)
    })

@app.route("/history")
def history():
    return jsonify(get_history(20))

@app.route("/dashboard")
def dashboard():
    conn = sqlite3.connect(DB)
    total_searches = conn.execute("SELECT COUNT(*) FROM search_history").fetchone()[0]
    conn.close()
    popular = get_popular_ingredients(10)
    cat_counts = df["category"].value_counts().to_dict()
    return jsonify({
        "total_recipes": len(df),
        "total_searches": total_searches,
        "popular_ingredients": popular,
        "category_counts": cat_counts,
        "history": get_history(10)
    })

if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)
