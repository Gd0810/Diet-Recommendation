"""Recipe search helpers for name, ingredient, and natural-language queries."""

import re


class RecipeSearchEngine:
    def __init__(self, recipes_df, ingredient_map=None):
        self.df = recipes_df
        self.ingredient_map = ingredient_map or {}

    def search(self, query, mode="name", filters=None, top_k=24):
        filters = filters or {}
        query = (query or "").strip().lower()
        pool = self._apply_filters(self.df, filters)

        if not query or pool.empty:
            return []

        if mode == "ingredient":
            scored = self._ingredient_search(pool, query)
        elif mode == "natural":
            scored = self._natural_search(pool, query)
        else:
            scored = self._name_search(pool, query)

        return scored[:top_k]

    def fridge_search(self, ingredients, exclude=None, top_k=20):
        pool = self._apply_exclude(self.df, exclude or [])
        wanted = [self._canonical(i) for i in ingredients if i]
        if not wanted or pool.empty:
            return []

        results = []
        for _, row in pool.iterrows():
            recipe_ingredients = [self._canonical(i) for i in row.get("ingredients_list", [])]
            joined = " ".join(recipe_ingredients)
            matches = sum(1 for item in wanted if item in joined)
            if matches:
                coverage = matches / max(1, len(wanted))
                rating = float(row.get("avg_rating", 0) or 0) / 5
                score = coverage * 0.75 + rating * 0.25
                results.append((row, score))

        results.sort(key=lambda item: item[1], reverse=True)
        return results[:top_k]

    def _name_search(self, pool, query):
        words = self._tokens(query)
        results = []
        for _, row in pool.iterrows():
            name = str(row.get("name", "")).lower()
            if query in name:
                score = 1.0
            else:
                score = sum(1 for word in words if word in name) / max(1, len(words))
            if score > 0:
                score += min(float(row.get("avg_rating", 0) or 0), 5) / 25
                results.append((row, score))
        results.sort(key=lambda item: item[1], reverse=True)
        return results

    def _ingredient_search(self, pool, query):
        terms = [self._canonical(t) for t in re.split(r"[,;]+", query) if t.strip()]
        results = []
        for _, row in pool.iterrows():
            ingredients = " ".join(str(i).lower() for i in row.get("ingredients_list", []))
            score = sum(1 for term in terms if term in ingredients) / max(1, len(terms))
            if score > 0:
                score += min(float(row.get("avg_rating", 0) or 0), 5) / 25
                results.append((row, score))
        results.sort(key=lambda item: item[1], reverse=True)
        return results

    def _natural_search(self, pool, query):
        words = self._tokens(query)
        results = []
        for _, row in pool.iterrows():
            haystack = " ".join([
                str(row.get("name", "")),
                str(row.get("description", "")),
                " ".join(map(str, row.get("ingredients_list", []))),
                " ".join(map(str, row.get("tags_list", []))),
            ]).lower()
            score = sum(1 for word in words if word in haystack) / max(1, len(words))
            if score > 0:
                score += min(float(row.get("avg_rating", 0) or 0), 5) / 25
                results.append((row, score))
        results.sort(key=lambda item: item[1], reverse=True)
        return results

    def _apply_filters(self, df, filters):
        pool = df

        max_minutes = filters.get("max_minutes") or filters.get("cook_time")
        if max_minutes:
            pool = pool[pool["minutes"] <= int(max_minutes)]

        max_calories = filters.get("max_calories")
        if max_calories:
            pool = pool[pool["calories"] <= float(max_calories)]

        min_rating = filters.get("min_rating")
        if min_rating:
            pool = pool[pool["avg_rating"] >= float(min_rating)]

        diet = filters.get("diet") or filters.get("diet_tag")
        if diet:
            pool = pool[pool["tags_list"].apply(lambda tags: diet in tags)]

        exclude = filters.get("exclude") or []
        return self._apply_exclude(pool, exclude)

    def _apply_exclude(self, df, exclude):
        if not exclude:
            return df
        terms = [str(item).lower() for item in exclude if str(item).strip()]
        if not terms:
            return df
        return df[~df["ingredients_list"].apply(
            lambda ingredients: any(term in " ".join(map(str, ingredients)).lower() for term in terms)
        )]

    def _canonical(self, ingredient):
        ingredient = str(ingredient).strip().lower()
        return self.ingredient_map.get(ingredient, ingredient)

    def _tokens(self, text):
        return [token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 1]
