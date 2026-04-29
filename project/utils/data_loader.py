"""Small data-loading helpers used by the Flask app."""

import warnings

import pandas as pd


def _load_ingr_map(path):
    """Load the ingredient mapping pickle produced by the Food.com dataset."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"dtype\(\): align should be passed")
        return pd.read_pickle(path)


def get_dataset_stats(data):
    """Return high-level counts and averages for the dashboard/API."""
    recipes_df = data.get("recipes_df")
    interactions = data.get("interactions")
    pp_recipes = data.get("pp_recipes")
    pp_users = data.get("pp_users")

    stats = {
        "recipes": int(len(recipes_df)) if recipes_df is not None else 0,
        "interactions": int(len(interactions)) if interactions is not None else 0,
        "pp_recipes": int(len(pp_recipes)) if pp_recipes is not None else 0,
        "pp_users": int(len(pp_users)) if pp_users is not None else 0,
    }

    if recipes_df is not None and not recipes_df.empty:
        for col in ("calories", "protein", "carbs", "total_fat", "avg_rating"):
            if col in recipes_df:
                stats[f"{col}_avg"] = round(float(recipes_df[col].fillna(0).mean()), 2)

    return stats
