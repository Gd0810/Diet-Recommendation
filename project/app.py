"""
Food Recommendation System - Flask Backend
Dataset: Food.com (Kaggle)
"""

from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import numpy as np
import ast, os, pickle
from utils.recommender import FoodRecommender
from utils.search import RecipeSearchEngine
from utils.data_loader import _load_ingr_map
from utils.bmi_engine import BMIEngine
from utils.diet_planner import DietPlanner

app = Flask(__name__)
app.secret_key = "food_rec_secret_2024"

# ─── Jinja2 custom filters ────────────────────────────────────────────────────
_CARD_EMOJIS = ["🍕","🍜","🥗","🍛","🥘","🍝","🥩","🍲","🥞","🍱","🍣","🥙","🌮","🍔","🥗","🍤"]

@app.template_filter("emoji_for")
def emoji_for_filter(idx):
    """Jinja2 filter: {{ recipe.id | emoji_for }} → food emoji."""
    return _CARD_EMOJIS[int(idx) % len(_CARD_EMOJIS)]

# ─── Load data once at startup ───────────────────────────────────────────────
print("Loading dataset...")
BASE = os.path.dirname(__file__)
DATA = os.path.join(BASE, "data")

recipes_df    = pd.read_csv(os.path.join(DATA, "RAW_recipes.csv"))
interactions  = pd.read_csv(os.path.join(DATA, "RAW_interactions.csv"))
pp_recipes    = pd.read_csv(os.path.join(DATA, "PP_recipes.csv"))
pp_users      = pd.read_csv(os.path.join(DATA, "PP_users.csv"))

ingr_map = _load_ingr_map(os.path.join(DATA, "ingr_map.pkl"))

# Parse nutrition into named columns
def parse_nutrition(row):
    try:
        n = ast.literal_eval(row)
        return pd.Series({
            "calories": n[0], "total_fat": n[1], "sugar": n[2],
            "sodium": n[3], "protein": n[4], "saturated_fat": n[5], "carbs": n[6]
        })
    except:
        return pd.Series([0]*7, index=["calories","total_fat","sugar","sodium","protein","saturated_fat","carbs"])

def parse_list_col(val):
    try:
        return ast.literal_eval(val)
    except:
        return []

recipes_df[["calories","total_fat","sugar","sodium","protein","saturated_fat","carbs"]] = \
    recipes_df["nutrition"].apply(parse_nutrition)
recipes_df["ingredients_list"] = recipes_df["ingredients"].apply(parse_list_col)
recipes_df["tags_list"]        = recipes_df["tags"].apply(parse_list_col)
recipes_df["minutes"]          = recipes_df["minutes"].clip(upper=600)  # cap outliers

# Compute average ratings per recipe
avg_ratings = interactions.groupby("recipe_id").agg(
    avg_rating=("rating","mean"), review_count=("rating","count")
).reset_index()
recipes_df = recipes_df.merge(avg_ratings, left_on="id", right_on="recipe_id", how="left")
recipes_df["avg_rating"] = recipes_df["avg_rating"].fillna(0)
recipes_df["review_count"] = recipes_df["review_count"].fillna(0)

# Build canonical ingredient map (raw → replaced)
ingr_map_dict = dict(zip(ingr_map["processed"], ingr_map["replaced"]))

# Initialize engines
recommender   = FoodRecommender(recipes_df, pp_recipes, interactions)
search_engine = RecipeSearchEngine(recipes_df, ingr_map_dict)
bmi_engine    = BMIEngine()
diet_planner  = DietPlanner(recipes_df)

print(f"Loaded {len(recipes_df):,} recipes and {len(interactions):,} interactions.")


# ─── Helper ──────────────────────────────────────────────────────────────────
def recipe_to_dict(row, score=None):
    """Convert a recipe DataFrame row to a JSON-serialisable dict."""
    return {
        "id":           int(row["id"]),
        "name":         str(row["name"]).title(),
        "minutes":      int(row.get("minutes", 0)),
        "calories":     round(float(row.get("calories", 0)), 1),
        "protein":      round(float(row.get("protein", 0)), 1),
        "carbs":        round(float(row.get("carbs", 0)), 1),
        "total_fat":    round(float(row.get("total_fat", 0)), 1),
        "avg_rating":   round(float(row.get("avg_rating", 0)), 1),
        "review_count": int(row.get("review_count", 0)),
        "n_steps":      int(row.get("n_steps", 0)),
        "n_ingredients":int(row.get("n_ingredients", 0)),
        "ingredients":  row.get("ingredients_list", [])[:10],
        "tags":         row.get("tags_list", [])[:12],
        "description":  str(row.get("description", ""))[:300],
        "steps_preview":parse_list_col(row.get("steps","[]"))[:3],
        "score":        round(float(score), 3) if score is not None else None,
    }


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    # Popular recipes for homepage
    popular = recipes_df[recipes_df["review_count"] >= 20].copy()
    popular["pop_score"] = popular["avg_rating"] * np.log1p(popular["review_count"])
    popular = popular.nlargest(12, "pop_score")
    trending = [recipe_to_dict(r) for _, r in popular.iterrows()]
    return render_template("index.html", trending=trending)


@app.route("/search")
def search_page():
    return render_template("index.html", trending=[])


@app.route("/bmi")
def bmi_page():
    return render_template("bmi.html")


@app.route("/plan")
def plan_page():
    return render_template("plan.html")


@app.route("/tracker")
def tracker_page():
    return render_template("tracker.html")


@app.route("/api/bmi", methods=["POST"])
def api_bmi():
    data = request.get_json() or {}
    try:
        profile = bmi_engine.analyse(
            height_cm=float(data["height"]),
            weight_kg=float(data["weight"]),
            age=int(data["age"]),
            gender=data.get("gender", "male"),
            activity=data.get("activity", "moderate"),
            goal=data.get("goal", "maintain"),
        )
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please provide valid height, weight, and age."}), 400

    session["diet_profile"] = profile
    return jsonify(profile)


@app.route("/api/plan", methods=["POST"])
def api_plan():
    data = request.get_json() or {}
    profile = data.get("profile") or session.get("diet_profile")
    if not profile:
        return jsonify({"error": "No health profile found. Complete BMI analysis first."}), 400

    plan = diet_planner.generate_weekly_plan(
        profile=profile,
        diet=data.get("diet", ""),
        exclude=data.get("exclude", []),
    )
    return jsonify({"plan": plan})


@app.route("/api/swap", methods=["POST"])
def api_swap():
    data = request.get_json() or {}
    profile = data.get("profile") or session.get("diet_profile")
    if not profile:
        return jsonify({"error": "No health profile found."}), 400

    meal = diet_planner.get_single_meal(
        meal_type=data.get("meal_type", "lunch"),
        profile=profile,
        diet=data.get("diet", ""),
        exclude=data.get("exclude", []),
        used_ids=data.get("used_ids", []),
    )
    return jsonify({"meal": meal})


@app.route("/api/tracker/log", methods=["POST"])
def api_tracker_log():
    data = request.get_json() or {}
    return jsonify({"ok": True, "logged": data})


@app.route("/api/search", methods=["POST"])
def api_search():
    data    = request.get_json()
    query   = data.get("query", "").strip()
    mode    = data.get("mode", "name")          # name | ingredient | natural
    filters = data.get("filters", {})

    if not query:
        return jsonify({"results": [], "count": 0})

    results = search_engine.search(query=query, mode=mode, filters=filters, top_k=24)
    return jsonify({
        "results": [recipe_to_dict(r, s) for r, s in results],
        "count": len(results),
        "query": query,
        "mode": mode
    })


@app.route("/api/fridge", methods=["POST"])
def api_fridge():
    """What can I make with these ingredients?"""
    data        = request.get_json()
    ingredients = [i.strip().lower() for i in data.get("ingredients", []) if i.strip()]
    exclude     = [i.strip().lower() for i in data.get("exclude", []) if i.strip()]

    if not ingredients:
        return jsonify({"results": [], "error": "No ingredients provided"})

    results = search_engine.fridge_search(ingredients, exclude=exclude, top_k=20)
    return jsonify({
        "results": [recipe_to_dict(r, s) for r, s in results],
        "count": len(results),
        "ingredients": ingredients
    })


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    """Personalised recommendations based on liked recipes."""
    data        = request.get_json()
    liked_ids   = data.get("liked_ids", [])
    filters     = data.get("filters", {})
    strategy    = data.get("strategy", "hybrid")   # content | popular | hybrid

    results = recommender.recommend(liked_ids=liked_ids, filters=filters,
                                    strategy=strategy, top_k=20)
    return jsonify({
        "results": [recipe_to_dict(r, s) for r, s in results],
        "strategy": strategy
    })


@app.route("/api/similar/<int:recipe_id>")
def api_similar(recipe_id):
    """Find recipes similar to a given recipe."""
    results = recommender.similar_to(recipe_id=recipe_id, top_k=12)
    return jsonify({"results": [recipe_to_dict(r, s) for r, s in results]})


@app.route("/api/substitutes", methods=["POST"])
def api_substitutes():
    """Return ingredient substitutions using ingr_map."""
    data       = request.get_json()
    ingredient = data.get("ingredient", "").strip().lower()
    canonical  = ingr_map_dict.get(ingredient, ingredient)

    # Recipes with similar canonical ingredient
    mask = recipes_df["ingredients_list"].apply(
        lambda lst: any(ingr_map_dict.get(i, i) == canonical for i in lst)
    )
    subs = recipes_df[mask].nlargest(8, "avg_rating")
    alternatives = ingr_map[ingr_map["replaced"] == canonical]["raw_ingr"].tolist()[:10]

    return jsonify({
        "canonical": canonical,
        "alternatives": alternatives,
        "recipes": [recipe_to_dict(r) for _, r in subs.iterrows()]
    })


@app.route("/api/recipe/<int:recipe_id>")
def api_recipe_detail(recipe_id):
    row = recipes_df[recipes_df["id"] == recipe_id]
    if row.empty:
        return jsonify({"error": "Recipe not found"}), 404
    row = row.iloc[0]
    d = recipe_to_dict(row)
    d["steps"] = parse_list_col(row.get("steps", "[]"))
    d["steps_full"] = d["steps"]
    d["ingredients_full"] = row.get("ingredients_list", [])
    return jsonify(d)


@app.route("/api/filters/options")
def api_filter_options():
    """Return available filter options for the UI."""
    return jsonify({
        "cuisines":    ["american","italian","asian","mexican","indian","french",
                        "chinese","japanese","mediterranean","greek","thai"],
        "diet_tags":   ["vegetarian","vegan","gluten-free","low-calorie","low-carb",
                        "low-fat","high-protein","low-sodium","diabetic","healthy"],
        "cook_times":  [15, 30, 45, 60, 90, 120],
        "calorie_ranges": [
            {"label":"Under 200 kcal","max":200},
            {"label":"200–400 kcal","min":200,"max":400},
            {"label":"400–600 kcal","min":400,"max":600},
            {"label":"600+ kcal","min":600}
        ]
    })


@app.route("/recipe/<int:recipe_id>")
def recipe_detail_page(recipe_id):
    """Full recipe detail page (server-rendered)."""
    row = recipes_df[recipes_df["id"] == recipe_id]
    if row.empty:
        return render_template("index.html", trending=[]), 404
    row = row.iloc[0]

    # Build a rich dict for the template
    recipe = recipe_to_dict(row)
    recipe["steps_list"]       = parse_list_col(row.get("steps", "[]"))
    recipe["ingredients_list"] = row.get("ingredients_list", [])
    recipe["tags_list"]        = row.get("tags_list", [])
    recipe["sugar"]            = round(float(row.get("sugar", 0)), 1)
    recipe["sodium"]           = round(float(row.get("sodium", 0)), 1)
    recipe["saturated_fat"]    = round(float(row.get("saturated_fat", 0)), 1)

    # Top reviews for this recipe
    rev_rows = interactions[interactions["recipe_id"] == recipe_id].copy()
    rev_rows = rev_rows[rev_rows["rating"] >= 4].sort_values("rating", ascending=False)
    reviews  = rev_rows[["user_id","rating","date","review"]].head(5).to_dict("records")

    # Emoji for the hero image placeholder
    loop_emoji = _CARD_EMOJIS[recipe_id % len(_CARD_EMOJIS)]

    return render_template(
        "recipe_detail.html",
        recipe=recipe,
        reviews=reviews,
        loop_emoji=loop_emoji,
    )


@app.route("/api/stats")
def api_stats():
    """Return high-level dataset statistics for the UI."""
    from utils.data_loader import get_dataset_stats
    data = dict(recipes_df=recipes_df, interactions=interactions,
                pp_recipes=pp_recipes, pp_users=pp_users)
    return jsonify(get_dataset_stats(data))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
