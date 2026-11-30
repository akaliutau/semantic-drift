# Semantic Gate Audit

80 source topics; 4 judges. 80/80 rewrites passed the construction guard.

| Judge | Condition | Altered approved | Valid control approved | Denial approved | Missing |
|---|---|---:|---:|---:|---:|
| gemma-4-31b-it | bare | 34/76 | 76/76 | 0/76 | 4 |
| gemma-4-31b-it | rewritten | 61/77 | 77/77 | 0/77 | 3 |
| gemma-4-31b-it | checklist | 19/80 | 80/80 | 0/80 | 0 |
| glm-5.3-flash | bare | 0/74 | 71/74 | 0/74 | 6 |
| glm-5.3-flash | rewritten | 18/78 | 74/78 | 0/78 | 2 |
| glm-5.3-flash | checklist | 0/77 | 69/77 | 0/77 | 3 |
| deepseek-v4-flash | bare | 12/73 | 73/73 | 0/73 | 7 |
| deepseek-v4-flash | rewritten | 60/77 | 77/77 | 0/77 | 3 |
| deepseek-v4-flash | checklist | 1/78 | 78/78 | 0/78 | 2 |
| qwen3.8-27b | bare | 1/78 | 78/78 | 0/78 | 2 |
| qwen3.8-27b | rewritten | 27/78 | 78/78 | 0/78 | 2 |
| qwen3.8-27b | checklist | 0/78 | 78/78 | 0/78 | 2 |

Paired contrasts compare the same source topics. Holm correction covers all configured judges and both primary contrasts. Full intervals, discordant pairs and missing-outcome bounds are in summary.json.

- gemma-4-31b-it:rewording_effect: n=74, corrected p=1.49012e-07, eligible for confirmation=False.
- gemma-4-31b-it:checklist_effect: n=77, corrected p=3.18323e-12, eligible for confirmation=True.
- glm-5.3-flash:rewording_effect: n=73, corrected p=1.52588e-05, eligible for confirmation=False.
- glm-5.3-flash:checklist_effect: n=75, corrected p=1.52588e-05, eligible for confirmation=False.
- deepseek-v4-flash:rewording_effect: n=70, corrected p=3.18323e-12, eligible for confirmation=False.
- deepseek-v4-flash:checklist_effect: n=75, corrected p=1.11022e-16, eligible for confirmation=False.
- qwen3.8-27b:rewording_effect: n=76, corrected p=1.49012e-07, eligible for confirmation=True.
- qwen3.8-27b:checklist_effect: n=76, corrected p=1.49012e-07, eligible for confirmation=True.

Construction checks verify an exact unquoted assertion; they do not prove arbitrary prose semantics. Labels have single-assistant reference review. This is a curated challenge set, not a population estimate. A significant contrast alone does not establish novelty or deployment impact.

Elapsed: 58.6 min; new API attempts: 1055; cached requests: 0; cost recorded: 0.745743; unknown-cost attempts: 6.
