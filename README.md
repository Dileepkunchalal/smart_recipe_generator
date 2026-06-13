# 🍳 Smart Recipe Generator

A machine learning-powered recipe recommendation web app built with Flask, Pandas, and Scikit-learn.

## Features
- Ingredient-based recipe search using TF-IDF + Cosine Similarity
- Category filters (Breakfast, Lunch, Dinner, Snacks)
- Match percentage, missing ingredients, cooking time, calories
- Search history saved in SQLite
- Analytics dashboard

## Setup & Run

```bash
pip install -r requirements.txt
python app.py
```

Then open: http://localhost:5000

## Tech Stack
- **Backend**: Python, Flask, SQLite
- **ML**: Scikit-learn (TF-IDF + Cosine Similarity), Pandas
- **Frontend**: HTML5, CSS3, JavaScript (vanilla)
- **Dataset**: 40 hand-curated recipes across 4 categories

## Example
Input: `tomato, onion, egg`
Output: Egg Tomato Curry — 92% match, missing: green chilli
