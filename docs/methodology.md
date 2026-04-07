# Methodology: Nutrition-First Dietary Advisory

## Motivation
Exact dish identification from images is unreliable in real-world Indian meals because many dishes share overlapping textures, shapes, and colors. A nutrition-first pipeline is more robust for health guidance since nutritional risk is primarily driven by ingredient composition and cooking style rather than the exact dish name.

## Nutrition Estimation Strategy
The model’s Top-3 visual predictions are treated as signals rather than final labels. A weighted nutrition estimate is computed by combining the per-100 g macro values associated with the Top-3 predicted classes. This avoids over-claiming precision, reduces the impact of single-class mistakes, and yields a stable estimate for downstream guidance.

## Data Sources and Assumptions
Nutrition values are sourced from the Indian Food Composition Tables (IFCT 2017, NIN Hyderabad). When dish-level data is unavailable, the closest standard ingredient is used as a proxy, and the mapping is recorded explicitly. This preserves transparency and makes the estimation process reproducible.

## Health Guidance Logic
Guidance is produced using conservative, rule-based thresholds on macronutrients (e.g., high carbohydrate or high fat). The rules determine who should limit or avoid the meal, portion guidance, and timing advice. This ensures the system remains cautious and clinically aligned without making diagnostic claims.

## Uncertainty Handling
The output intentionally avoids showing exact dish names or raw confidence scores. Instead, it uses wording such as “Estimated based on visual analysis” and “May vary by preparation.” This acknowledges uncertainty while keeping the interface focused on health impact rather than model ambiguity.

## Practical Implications
This approach improves real-world usability by emphasizing actionable nutrition and health guidance rather than brittle dish labels. It is safer for end users, easier to validate in academic settings, and more defensible in peer review due to explicit limitations and data provenance.
