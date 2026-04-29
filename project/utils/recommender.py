"""Personalized and similar-recipe recommendation helpers."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FoodRecommender:
    def __init__(self, recipes_df, pp_recipes=None, interactions=None):
        self.df = recipes_df.reset_index(drop=True)
        self.pp_recipes = pp_recipes
        self.interactions = interactions
        self.id_to_pos = {int(row_id): pos for pos, row_id in enumerate(self.df["id"])}
        self._vectorizer = None
        self._matrix = None

    def recommend(self, liked_ids=None, filters=None, strategy="hybrid", top_k=20):
        liked_ids = [int(item) for item in (liked_ids or []) if str(item).strip()]
        pool = self._apply_filters(self.df, filters or {})
        pool = pool[~pool["id"].isin(liked_ids)]

        if pool.empty:
            return []

        if strategy == "popular" or not liked_ids:
            return self._popular(pool, top_k)

        content = self._content_scores(liked_ids, pool)
        if strategy == "content":
            return content[:top_k]

        popular = self._popularity_scores(pool)
        pop_by_id = {int(row["id"]): score for row, score in popular}
        hybrid = []
        for row, content_score in content:
            pop_score = pop_by_id.get(int(row["id"]), 0)
            hybrid.append((row, content_score * 0.75 + pop_score * 0.25))
        hybrid.sort(key=lambda item: item[1], reverse=True)
        return hybrid[:top_k]

    def similar_to(self, recipe_id, top_k=12):
        recipe_id = int(recipe_id)
        if recipe_id not in self.id_to_pos:
            return []

        self._ensure_content_matrix()
        pos = self.id_to_pos[recipe_id]
        sims = cosine_similarity(self._matrix[pos], self._matrix).ravel()
        order = sims.argsort()[::-1]

        results = []
        for idx in order:
            row = self.df.iloc[int(idx)]
            if int(row["id"]) == recipe_id:
                continue
            results.append((row, float(sims[idx])))
            if len(results) >= top_k:
                break
        return results

    def _content_scores(self, liked_ids, pool):
        valid_positions = [self.id_to_pos[rid] for rid in liked_ids if rid in self.id_to_pos]
        if not valid_positions:
            return self._popular(pool, len(pool))

        self._ensure_content_matrix()
        profile = self._matrix[valid_positions].mean(axis=0)
        pool_positions = [self.id_to_pos[int(row_id)] for row_id in pool["id"]]
        sims = cosine_similarity(profile, self._matrix[pool_positions]).ravel()

        results = [(pool.iloc[i], float(score)) for i, score in enumerate(sims)]
        results.sort(key=lambda item: item[1], reverse=True)
        return results

    def _popular(self, pool, top_k):
        results = self._popularity_scores(pool)
        return results[:top_k]

    def _popularity_scores(self, pool):
        max_reviews = max(float(pool["review_count"].fillna(0).max()), 1.0)
        results = []
        for _, row in pool.iterrows():
            rating = float(row.get("avg_rating", 0) or 0) / 5
            reviews = float(row.get("review_count", 0) or 0) / max_reviews
            score = rating * 0.7 + reviews * 0.3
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
        if exclude:
            terms = [str(item).lower() for item in exclude if str(item).strip()]
            pool = pool[~pool["ingredients_list"].apply(
                lambda ingredients: any(term in " ".join(map(str, ingredients)).lower() for term in terms)
            )]

        return pool

    def _ensure_content_matrix(self):
        if self._matrix is not None:
            return

        corpus = self.df.apply(self._recipe_text, axis=1)
        self._vectorizer = TfidfVectorizer(stop_words="english", max_features=25000)
        self._matrix = self._vectorizer.fit_transform(corpus)

    def _recipe_text(self, row):
        return " ".join([
            str(row.get("name", "")),
            str(row.get("description", "")),
            " ".join(map(str, row.get("ingredients_list", []))),
            " ".join(map(str, row.get("tags_list", []))),
        ])
