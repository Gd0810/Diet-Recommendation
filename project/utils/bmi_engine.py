"""
BMIEngine — calculates BMI, category, TDEE (Total Daily Energy Expenditure),
target calories, and macro targets based on user profile and health goal.
"""


class BMIEngine:

    # Activity level multipliers (Mifflin-St Jeor TDEE)
    ACTIVITY = {
        "sedentary":  1.2,    # desk job, no exercise
        "light":      1.375,  # 1-3 days/week
        "moderate":   1.55,   # 3-5 days/week
        "active":     1.725,  # 6-7 days/week
        "very_active":1.9,    # athlete / physical job
    }

    # Goal calorie adjustments
    GOAL_DELTA = {
        "lose_fast":  -750,   # ~0.7 kg/week loss
        "lose":       -500,   # ~0.5 kg/week loss
        "maintain":   0,
        "gain":       +300,   # lean bulk
        "gain_fast":  +500,
    }

    # Macro splits [protein%, carbs%, fat%] per goal
    MACRO_SPLITS = {
        "lose_fast": (0.40, 0.30, 0.30),
        "lose":      (0.35, 0.35, 0.30),
        "maintain":  (0.30, 0.40, 0.30),
        "gain":      (0.30, 0.45, 0.25),
        "gain_fast": (0.30, 0.45, 0.25),
    }

    def bmi(self, height_cm, weight_kg):
        h = height_cm / 100
        return round(weight_kg / (h * h), 1)

    def category(self, bmi_val):
        if bmi_val < 16.0:   return "Severely Underweight", "danger"
        if bmi_val < 18.5:   return "Underweight",          "warning"
        if bmi_val < 25.0:   return "Healthy Weight",       "success"
        if bmi_val < 30.0:   return "Overweight",           "warning"
        if bmi_val < 35.0:   return "Obese (Class I)",      "danger"
        if bmi_val < 40.0:   return "Obese (Class II)",     "danger"
        return                      "Obese (Class III)",     "danger"

    def ideal_weight_range(self, height_cm):
        h = height_cm / 100
        low  = round(18.5 * h * h, 1)
        high = round(24.9 * h * h, 1)
        return low, high

    def bmr(self, weight_kg, height_cm, age, gender):
        """Mifflin-St Jeor Basal Metabolic Rate."""
        if gender == "female":
            return 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
        return 10 * weight_kg + 6.25 * height_cm - 5 * age + 5

    def tdee(self, bmr_val, activity):
        mult = self.ACTIVITY.get(activity, 1.55)
        return round(bmr_val * mult)

    def target_calories(self, tdee_val, goal):
        delta = self.GOAL_DELTA.get(goal, 0)
        return max(1200, tdee_val + delta)  # never below 1200 kcal

    def macros(self, target_kcal, goal):
        p_pct, c_pct, f_pct = self.MACRO_SPLITS.get(goal, (0.30, 0.40, 0.30))
        return {
            "protein_g": round(target_kcal * p_pct / 4),   # 4 kcal/g
            "carbs_g":   round(target_kcal * c_pct / 4),
            "fat_g":     round(target_kcal * f_pct / 9),   # 9 kcal/g
        }

    def meal_split(self, target_kcal):
        """Split daily calories across 4 meals."""
        return {
            "breakfast": round(target_kcal * 0.25),
            "lunch":     round(target_kcal * 0.35),
            "dinner":    round(target_kcal * 0.30),
            "snack":     round(target_kcal * 0.10),
        }

    def health_tips(self, category_name, goal):
        tips_map = {
            "Severely Underweight": [
                "Consult a doctor or dietitian immediately.",
                "Aim for calorie-dense, nutrient-rich foods.",
                "Eat 5–6 small meals per day.",
                "Include healthy fats: nuts, avocado, olive oil.",
            ],
            "Underweight": [
                "Increase calorie intake gradually (300–500 kcal/day).",
                "Include strength training 3x/week to build muscle.",
                "Eat high-protein foods: eggs, legumes, lean meats.",
                "Add healthy calorie boosters: nut butter, full-fat dairy.",
            ],
            "Healthy Weight": [
                "Maintain current eating habits and activity level.",
                "Focus on micronutrient variety — eat all colour groups.",
                "Stay hydrated: 2–3 litres of water daily.",
                "Aim for 150 min moderate exercise per week.",
            ],
            "Overweight": [
                "Create a modest calorie deficit (300–500 kcal/day).",
                "Prioritise protein to preserve muscle mass.",
                "Limit added sugars and ultra-processed foods.",
                "Add 30 min brisk walking or cardio daily.",
            ],
        }
        # Default for obese categories
        default = [
            "Consult a healthcare professional before starting a diet.",
            "Start with a sustainable 500 kcal/day deficit.",
            "Track meals consistently — awareness is the first step.",
            "Focus on whole foods: vegetables, lean protein, whole grains.",
            "Begin with low-impact exercise: walking, swimming.",
        ]
        return tips_map.get(category_name, default)

    def analyse(self, height_cm, weight_kg, age, gender, activity, goal):
        """Full profile analysis. Returns a dict consumed by the diet planner."""
        bmi_val      = self.bmi(height_cm, weight_kg)
        cat, status  = self.category(bmi_val)
        bmr_val      = self.bmr(weight_kg, height_cm, age, gender)
        tdee_val     = self.tdee(bmr_val, activity)
        target_kcal  = self.target_calories(tdee_val, goal)
        macro_targets= self.macros(target_kcal, goal)
        ideal_lo, ideal_hi = self.ideal_weight_range(height_cm)

        return {
            # inputs
            "height_cm":   height_cm,
            "weight_kg":   weight_kg,
            "age":         age,
            "gender":      gender,
            "activity":    activity,
            "goal":        goal,
            # outputs
            "bmi":         bmi_val,
            "category":    cat,
            "status":      status,          # success / warning / danger
            "bmr":         round(bmr_val),
            "tdee":        tdee_val,
            "target_calories": target_kcal,
            "ideal_weight_low":  ideal_lo,
            "ideal_weight_high": ideal_hi,
            "weight_to_lose": round(max(0, weight_kg - ideal_hi), 1),
            "weight_to_gain": round(max(0, ideal_lo - weight_kg), 1),
            "macros":      macro_targets,
            "meal_split":  self.meal_split(target_kcal),
            "tips":        self.health_tips(cat, goal),
        }