"""
DietPlanner — generates 7-day meal plans from the Food.com recipe dataset
by matching recipes to calorie + macro targets per meal slot.
"""

import numpy as np
import pandas as pd


# Meal-type tag keywords used for filtering
MEAL_TAGS = {
    "breakfast": ["breakfast", "morning", "brunch", "eggs", "pancakes", "oatmeal", "cereal", "smoothie"],
    "lunch":     ["lunch", "salad", "sandwich", "soup", "wrap", "light-lunch"],
    "dinner":    ["dinner", "main-dish", "entree", "supper", "one-dish-meal", "casseroles"],
    "snack":     ["snack", "appetizers", "finger-food", "low-calorie", "healthy-2", "fruit"],
}

DIET_TAGS = {
    "vegetarian": "vegetarian",
    "vegan":      "vegan",
    "gluten-free":"gluten-free",
    "low-carb":   "very-low-carbs",
    "low-fat":    "low-fat",
    "low-sodium": "low-sodium",
    "high-protein":"high-protein",
    "diabetic":   "diabetic",
    "healthy":    "healthy",
}

DAYS = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
MEALS = ["breakfast","lunch","dinner","snack"]


class DietPlanner:
    def __init__(self, recipes_df):
        self.df = recipes_df.copy().reset_index(drop=True)
        self._build_meal_pools()

    def _has_tag(self, tags_list, keywords):
        return any(k in t for t in tags_list for k in keywords)

    def _build_meal_pools(self):
        """Pre-filter recipes into meal-type pools for fast lookup."""
        self.pools = {}
        for meal_type, keywords in MEAL_TAGS.items():
            mask = self.df["tags_list"].apply(lambda t: self._has_tag(t, keywords))
            self.pools[meal_type] = self.df[mask].copy()
        # Fallback pool: all recipes sorted by rating
        self.fallback = self.df[self.df["avg_rating"] >= 3.5].copy()
        print("Meal pools:", {k: len(v) for k, v in self.pools.items()})

    def _apply_diet(self, pool, diet):
        if not diet or diet not in DIET_TAGS:
            return pool
        tag = DIET_TAGS[diet]
        filtered = pool[pool["tags_list"].apply(lambda t: tag in t)]
        return filtered if len(filtered) >= 5 else pool

    def _apply_exclude(self, pool, exclude):
        if not exclude:
            return pool
        exclude_lower = [e.lower() for e in exclude]
        def safe(ingr_list):
            return not any(ex in " ".join(ingr_list).lower() for ex in exclude_lower)
        return pool[pool["ingredients_list"].apply(safe)]

    def _pick_meal(self, meal_type, target_kcal, tolerance, diet, exclude, used_ids):
        """Pick one recipe matching the calorie target from the appropriate pool."""
        pool = self.pools.get(meal_type, self.fallback)
        pool = self._apply_diet(pool, diet)
        pool = self._apply_exclude(pool, exclude)

        # Exclude already-used recipes for variety
        pool = pool[~pool["id"].isin(used_ids)]

        # Calorie range filter
        lo = max(50, target_kcal - tolerance)
        hi = target_kcal + tolerance
        within = pool[(pool["calories"] >= lo) & (pool["calories"] <= hi)]

        # Widen tolerance if too few options
        if len(within) < 3:
            within = pool[(pool["calories"] >= lo * 0.6) & (pool["calories"] <= hi * 1.5)]
        if within.empty:
            within = pool if not pool.empty else self.fallback

        if within.empty:
            return None

        # Weighted random pick favouring higher-rated recipes
        weights = (within["avg_rating"].fillna(3) + 1) ** 2
        weights = weights / weights.sum()
        chosen  = within.sample(1, weights=weights).iloc[0]
        return chosen

    def get_single_meal(self, meal_type, profile, diet="", exclude=None, used_ids=None):
        target_kcal = profile.get("meal_split", {}).get(meal_type, 400)
        tolerance   = int(target_kcal * 0.35)
        used_ids    = set(used_ids or [])
        row = self._pick_meal(meal_type, target_kcal, tolerance, diet, exclude or [], used_ids)
        if row is None:
            return None
        return self._meal_dict(row, meal_type, target_kcal)

    def _meal_dict(self, row, meal_type, target_kcal):
        return {
            "meal_type":    meal_type,
            "id":           int(row["id"]),
            "name":         str(row["name"]).title(),
            "calories":     round(float(row["calories"]), 1),
            "protein":      round(float(row["protein"]), 1),
            "carbs":        round(float(row["carbs"]), 1),
            "total_fat":    round(float(row["total_fat"]), 1),
            "sugar":        round(float(row["sugar"]), 1),
            "minutes":      int(row["minutes"]),
            "avg_rating":   round(float(row["avg_rating"]), 1),
            "ingredients":  row["ingredients_list"][:6],
            "tags":         row["tags_list"][:5],
            "target_kcal":  target_kcal,
            "calorie_diff": round(float(row["calories"]) - target_kcal, 1),
        }

    def generate_weekly_plan(self, profile, diet="", exclude=None):
        """
        Generate a 7-day meal plan.
        Returns a list of 7 day-objects, each with breakfast/lunch/dinner/snack.
        """
        exclude  = exclude or []
        used_ids = set()
        plan     = []

        for day in DAYS:
            day_data   = {"day": day, "meals": {}, "totals": {}}
            day_kcal   = 0
            day_protein= 0
            day_carbs  = 0
            day_fat    = 0

            for meal_type in MEALS:
                target_kcal = profile.get("meal_split", {}).get(meal_type, 400)
                tolerance   = int(target_kcal * 0.35)
                row = self._pick_meal(meal_type, target_kcal, tolerance, diet, exclude, used_ids)

                if row is not None:
                    meal = self._meal_dict(row, meal_type, target_kcal)
                    used_ids.add(meal["id"])
                    day_data["meals"][meal_type] = meal
                    day_kcal    += meal["calories"]
                    day_protein += meal["protein"]
                    day_carbs   += meal["carbs"]
                    day_fat     += meal["total_fat"]

            day_data["totals"] = {
                "calories": round(day_kcal, 1),
                "protein":  round(day_protein, 1),
                "carbs":    round(day_carbs, 1),
                "fat":      round(day_fat, 1),
                "target":   profile.get("target_calories", 2000),
                "deficit":  round(profile.get("target_calories", 2000) - day_kcal, 1),
            }
            plan.append(day_data)

        return plan

    def find_by_calories(self, target_kcal, tolerance=100, diet="", top_k=12):
        """Return recipes closest to a calorie target."""
        pool = self._apply_diet(self.df, diet)
        pool = pool[(pool["calories"] >= target_kcal - tolerance) &
                    (pool["calories"] <= target_kcal + tolerance)].copy()
        if pool.empty:
            pool = self.df
        pool["diff"] = (pool["calories"] - target_kcal).abs()
        pool = pool.sort_values(["diff","avg_rating"], ascending=[True, False])
        return [pool.iloc[i] for i in range(min(top_k, len(pool)))]