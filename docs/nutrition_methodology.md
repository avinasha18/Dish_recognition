# Nutrition Estimation Methodology

## Rationale for Food Grouping
Dish-level visual classification in Indian cuisine is challenging because many dishes share overlapping visual features (e.g., chapati vs. kathi roll). To reduce misleading precision, predictions are aggregated into higher-level food groups. Grouping stabilizes nutrition estimation by focusing on shared ingredient profiles rather than exact dish names.

## Why Group-Based Nutrition Is More Reliable
Nutrition varies primarily with base ingredients (e.g., wheat, rice, legumes, dairy). Group-level estimates use canonical nutrition profiles derived from public food composition tables rather than attempting to infer exact recipes. This approach avoids over-claiming precision and provides a more consistent nutritional signal for real-world use.

## Handling Uncertainty
The system uses the model’s Top-3 predictions and selects a dominant food group based on their combined confidence. The response includes “likely foods” with confidence scores and a clear note that nutrition is estimated at the group level. When mapping is approximate (proxy ingredients), it is explicitly documented in the nutrition dataset.

## Data Sources
Nutrition values are sourced from the Indian Food Composition Tables (IFCT 2017, NIN Hyderabad). When dish-level entries are not available, the closest standard ingredients are used as proxies with mapping notes. All values are reported on a per-100g basis.

---

# React UI Guidance (Design-Only)

## Core Display
- Show calories prominently at the top of the result card.
- Present protein, carbs, fat (and fiber if available) as horizontal progress bars.
- Label nutrition basis clearly (e.g., “per 100 g”).

## Uncertainty & Transparency
- Display the confidence note directly under the nutrition summary.
- Add a “Likely foods” dropdown showing Top-3 predictions with confidence percentages.
- Avoid highlighting a single dish name as the “final” answer.

## UX Details
- Use neutral, informative wording (e.g., “Estimated nutrition from food group”).
- Include a small info tooltip near nutrition values to explain group-based estimation.
- Keep layout compact and data-first (avoid large dish imagery or brand-heavy UI).
