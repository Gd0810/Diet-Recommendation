"""
prepare_data.py — Diet Recommendation System
============================================================
Run this ONCE before starting the Flask app.
Preprocesses the Food.com dataset and builds diet-specific indices.

Usage:
    python prepare_data.py
"""

import os, ast, time, pickle
import pandas as pd
import numpy as np

BASE   = os.path.dirname(__file__)
DATA   = os.path.join(BASE, "data")
MODELS = os.path.join(BASE, "models")
os.makedirs(MODELS, exist_ok=True)

# ─── Step 1: Load ─────────────────────────────────────────────────────────────
print("\n[1/4] Loading dataset...")
t0 = time.time()

recipes_df   = pd.read_csv(os.path.join(DATA, "RAW_recipes.csv"))
interactions = pd.read_csv(os.path.join(DATA, "RAW_interactions.csv"))
pp_recipes   = pd.read_csv(os.path.join(DATA, "PP_recipes.csv"))

print(f"  Loaded {len(recipes_df):,} recipes in {time.time()-t0:.1f}s")

# ─── Step 2: Parse features ───────────────────────────────────────────────────
print("\n[2/4] Parsing nutrition, tags, ingredients...")

def parse_list(val):
    try:    return ast.literal_eval(val)
    except: return []

def parse_nutrition(val):
    try:
        n = ast.literal_eval(val)
        return pd.Series({
            "calories":n[0],"total_fat":n[1],"sugar":n[2],
            "sodium":n[3],"protein":n[4],"sat_fat":n[5],"carbs":n[6]
        })
    except:
        return pd.Series([0]*7, index=["calories","total_fat","sugar","sodium","protein","sat_fat","carbs"])

recipes_df[["calories","total_fat","sugar","sodium","protein","sat_fat","carbs"]] = \
    recipes_df["nutrition"].apply(parse_nutrition)
recipes_df["ingredients_list"] = recipes_df["ingredients"].apply(parse_list)
recipes_df["tags_list"]        = recipes_df["tags"].apply(parse_list)
recipes_df["minutes"]          = recipes_df["minutes"].clip(upper=600)

# Merge ratings
avg_ratings = interactions.groupby("recipe_id").agg(
    avg_rating=("rating","mean"), review_count=("rating","count")
).reset_index()
recipes_df = recipes_df.merge(avg_ratings, left_on="id", right_on="recipe_id", how="left")
recipes_df["avg_rating"].fillna(0, inplace=True)
recipes_df["review_count"].fillna(0, inplace=True)

# Clean calorie outliers
recipes_df = recipes_df[(recipes_df["calories"] > 10) & (recipes_df["calories"] < 2000)]
print(f"  Usable recipes after cleaning: {len(recipes_df):,}")

# ─── Step 3: Build meal-type pools ────────────────────────────────────────────
print("\n[3/4] Categorising recipes into meal-type pools...")

MEAL_TAGS = {
    "breakfast": ["breakfast","morning","brunch","eggs","pancakes","oatmeal","cereal","smoothie","muffins"],
    "lunch":     ["lunch","salad","sandwich","soup","wrap","light-lunch","quick-and-easy"],
    "dinner":    ["dinner","main-dish","entree","supper","one-dish-meal","casseroles","weeknight"],
    "snack":     ["snack","appetizers","finger-food","low-calorie","healthy-2","fruit","healthy"],
}

DIET_TAGS = {
    "vegetarian":"vegetarian", "vegan":"vegan", "gluten-free":"gluten-free",
    "low-carb":"very-low-carbs", "low-fat":"low-fat", "low-sodium":"low-sodium",
    "high-protein":"high-protein", "diabetic":"diabetic", "healthy":"healthy",
}

def has_tag(tags_list, keywords):
    return any(k in t for t in tags_list for k in keywords)

meal_pools = {}
for meal_type, keywords in MEAL_TAGS.items():
    mask = recipes_df["tags_list"].apply(lambda t: has_tag(t, keywords))
    meal_pools[meal_type] = recipes_df[mask].index.tolist()
    print(f"  {meal_type:10s}: {sum(mask):,} recipes")

# ─── Step 4: Save preprocessed data ──────────────────────────────────────────
print("\n[4/4] Saving preprocessed data...")

recipes_df.to_pickle(os.path.join(MODELS, "diet_recipes.pkl"))

meta = {
    "meal_pools": meal_pools,
    "diet_tags":  DIET_TAGS,
    "n_recipes":  len(recipes_df),
}
with open(os.path.join(MODELS, "diet_meta.pkl"), "wb") as f:
    pickle.dump(meta, f)

# Calorie distribution stats
stats = {
    "calories_mean":   float(recipes_df["calories"].mean()),
    "calories_median": float(recipes_df["calories"].median()),
    "calories_std":    float(recipes_df["calories"].std()),
    "protein_mean":    float(recipes_df["protein"].mean()),
    "carbs_mean":      float(recipes_df["carbs"].mean()),
}
with open(os.path.join(MODELS, "diet_stats.pkl"), "wb") as f:
    pickle.dump(stats, f)

print(f"  Saved diet_recipes.pkl, diet_meta.pkl, diet_stats.pkl to models/")
print("\n" + "="*50)
print("  DATA PREPARATION COMPLETE")
print("="*50)
print(f"  Total usable recipes : {len(recipes_df):,}")
print(f"  Avg calories/recipe  : {stats['calories_mean']:.1f} kcal")
print(f"  Avg protein          : {stats['protein_mean']:.1f}g")
for k,v in meal_pools.items():
    print(f"  {k:12s} pool : {len(v):,}")
print("="*50)
print("\nReady. Run: python app.py\n")