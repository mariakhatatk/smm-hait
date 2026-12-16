# Synthetic task-performance dataset, v2

`../smm_task_performance_v2.csv` was produced by `generate_dataset.py` (seed 2026). Run `python generate_dataset.py` to reproduce it exactly. All coefficients, and every worker's hidden traits, are saved in `../generation_params.json`.

The original file, `../realistic_task_performance_data.csv`, has **not** been modified.

## What stayed the same

- The same 27 columns, column names, categories and value ranges.
- 1,050 tasks and 20 workers (H001–H020).
- The same paper concepts: experience, task complexity, tacit/implicit/explicit knowledge, communication, collaboration, human state, outcome.

## What was fixed (`python audit_dataset.py <csv>`)

| Check | Original | v2 |
|---|---|---|
| P(Success \| FocusLevel = High) | 1.00 (leak) | 0.55 |
| P(Success \| SatisfactionLevel = High) | 1.00 (leak) | 0.87 (post-task, flagged) |
| One accuracy threshold reproduces TaskOutcome | 100 % | 85 % |
| AUC, teaming/SMM variables only | 0.50 (pure noise) | 0.53–0.61 (small, real effect) |
| AUC, all pre-task variables | 0.99 (too easy) | ~0.80 |
| corr(Communication, Accuracy): Explicit / Tacit | −0.05 / +0.06 | +0.07 / +0.18 |
| Within-worker learning, corr(task order, accuracy) | 0.00 | +0.14 (Novice +0.27) |
| Workers with more than one ExperienceLevel | 20 / 20 | 0 / 20 |
| TaskEndTime before TaskStartTime | 47 % | 0 % |
| Fatigue = 11 − Motivation | 100 % | chance level |
| Novice success rate | 0 % | 28 % |
| Overall success rate | 43 % | 45 % |

## Generative process (text for the paper's dataset section)

**Workers.** Each of the 20 workers has a fixed experience level (6 novice, 8 intermediate, 6 expert). Each also has a latent ability, a learning rate, a communication propensity, a motivation baseline, a stress trait and a skill type.

**Schedule.** Tasks are scheduled on 2023 working days within an 08:00–16:00 shift.

**Pre-task state.** For every task, the generator first draws the task context (type, complexity, knowledge type, working conditions, tools) and the worker's pre-task state (fatigue, motivation, stress, communication, confidence).

**Performance score.** These feed a latent performance score

z = ability + experience + practice(n) + complexity
  + β_comm(KnowledgeType)·communication + β_collab(KnowledgeType)·collaboration
  + focus + stress + feedback delay + skill/tool fit + ε,  ε ~ N(0, 0.45)

- **Practice.** practice(n) = G·(1 − e^(−k·n)) is an exponential learning curve over the worker's number of prior tasks n.
- **Knowledge moderation.** The communication and collaboration coefficients are largest for tacit knowledge (0.22), smaller for implicit (0.13) and close to zero for explicit (0.04). This encodes the assumption that tacit knowledge has to be transferred through interaction, which is why a shared mental model is needed.
- **Observed metrics.** Accuracy, completion time and efficiency are noisy functions of z.
- **Outcome.** TaskOutcome comes from a probabilistic quality check, P(success) = σ((accuracy − 72)/3.5 − overtime).
- **Satisfaction.** SatisfactionLevel is recorded after the task. It depends on the outcome, so it must not be used to predict the outcome.

**Limitation to state in the paper.** The effect sizes are modelling assumptions chosen to be directionally consistent with the literature. They are not estimates from a factory, so the results show behaviour under these assumptions, not empirical effect sizes.

**Leakage rule.** See `data_dictionary.csv`. Predictors of TaskOutcome must be pre-task or during-task variables only. Exclude Accuracy, Efficiency, CompletionTime, TaskEndTime and SatisfactionLevel, and use worker-grouped cross-validation.
