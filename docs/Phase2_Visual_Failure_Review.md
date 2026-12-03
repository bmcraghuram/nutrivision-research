# Development failure case review

The frozen DINOv2 seed-42 prototype-cosine policy makes three accepted known-label errors on the 380-image known audit subset. All three are reviewed here, together with the highest-scoring accepted unfamiliar image from each of the five source categories. This is a purposive case review after selection, not a prevalence estimate, new test or food-expert label audit. No labels or policies change.

`research/results/phase2_v1/visual_cases.json` stores source IDs, image hashes, predictions, scores and cutoff; `visual_review.json` stores AI-assisted observations and uncertainty. The photographs remain in the local official dataset. Reproduce the local full-photo sheet with `python -m research.phase2.review_cases`; it is saved in `runs/phase2_v1/visual_cases.png`. These views show full photos rather than exact model crops, so they cannot establish which pixels caused a decision.

| Source ID | Predicted known class | Visible observation |
|---|---|---|
| caesar_salad/3492581.jpg | hamburger | Salad shares a plate with a sizeable sandwich-like item; the sandwich type is not adjudicated. |
| hamburger/1545728.jpg | omelette | A yellow-topped burger/open-sandwich-like item, chips and garnish compete visually. |
| pizza/220910.jpg | omelette | Rectangular orange/yellow-topped slices have an ambiguous recipe appearance. |
| beignets/840684.jpg | apple_pie | Browned dessert with a white scoop/topping; ingredients are not certified. |
| caprese_salad/1621053.jpg | caesar_salad | Leafy greens and cucumber/tomato-like components resemble the coarse salad category. |
| churros/1367920.jpg | french_fries | Elongated golden fried pieces share shape/texture with fries; taste is unavailable to a visual model. |
| dumplings/3906101.jpg | caesar_salad | Leafy wraps/greens and pale noodle-like material; the primary dumpling subject is unclear at this scale. No relabeling. |
| falafel/424280.jpg | french_fries | Fries visibly coexist with patty-like food and flatbread. The predicted known side food is present despite the unfamiliar source label. |

These cases motivate separating recipe similarity, multiple foods and uncertain primary subjects. In particular, source-category OOD is not identical to absence of every known food. They do not establish aggregate label-noise frequency, causal model attention or a universally effective crop intervention. Full category/accepted-label confusion counts in the numerical analysis provide systematic context; expert, blinded multi-label annotation would be needed for stronger semantic conclusions. Official training-label noise is documented by the [dataset authors](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/).
