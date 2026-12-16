# SMM-HAIT: model description (ODD protocol)

This document describes the model that produced the results of the article *"Knowledge Modeling for Human-AI Teaming
using Shared Mental Models in Smart Factories under Industry 5.0"*. It follows the ODD protocol, second update
(Grimm et al., 2020, *JASSS* 23(2), doi:10.18564/jasss.4259). It describes the locked model (design lock of
19 Nov 2026, recorded in `results/final/LOCK.txt`); all values are the defaults in `configs/default.yaml`. Where this document and the code differ,
the code is authoritative. Section numbers "Sec." refer to the article.

The earlier design specification (`docs/ODD_model_specification.md`, draft v0.9) was written before the code and the
design lock. It records how the design was reached; this document replaces it as the description of the final model.

---

## 1. Purpose and patterns

**Purpose.** To test whether an explicit, dynamically aligned shared mental model (SMM) between a human operator and an
AI coordinator improves task success, time per task and reliance on the AI in a manufacturing cell, and under which
conditions it does not.

**Patterns used for evaluation.** (i) The AI's prediction of task success improves with training data and drops to
chance with shuffled labels (E0). (ii) Trust follows the AI's accuracy. (iii) Mismatch repair converges geometrically
and its number of rounds follows Eq. 3. (iv) A validated knowledge item reduces the initial mismatch on its task
pattern (E8).

## 2. Entities, state variables and scales

| Entity | State variables |
|---|---|
| Human operator *H_i* (20; 20–200 in E7) | mental model *M_H* (5 dimensions), fatigue, stress, knowledge *K_h,i*, practice (tasks done so far), trust *T_i* in the AI; hidden traits (ability, response to communication, etc.) known only to the environment |
| AI coordinator (1) | mental model *M_A* per task, Random-Forest model of P(success), Bayesian teammate model (Beta posterior per operator and task type), knowledge *K_a*, case store |
| SMM knowledge graph *G* | task model (patterns π = task type × complexity × knowledge type, their knowledge type and risk), team model (capability per operator and task type, experience), situation model (time-stamped strain), interaction model (trust); knowledge items with status candidate / validated / deprecated; every triple has a source and a time stamp |
| Task *q* | type (assembly, quality inspection, machine setup), complexity (easy, medium, hard), knowledge type (explicit, implicit, tacit), tools, requested operator, free-text request *x* |
| Environment | response model that produces accuracy, completion time and success of every executed task (Sec. 4.9) |

**Mental-model dimensions** (values in [0, 1]; Table 4 of the article): *m1* task difficulty, *m2* knowledge-transfer
need, *m3* capability of the operator for the task type, *m4* current strain, *m5* expected success.

| Dimension | Human *M_H* | AI *M_A* |
|---|---|---|
| m1 difficulty | complexity: easy 0.2, medium 0.5, hard 0.8 | same map, complexity as read from the request |
| m2 knowledge need | knowledge type: explicit 0, implicit 0.5, tacit 1 | same map, knowledge type as read |
| m3 capability | confidence (low 0.30, medium 0.55, high 0.80) ± 0.10 for the performance trend | 0.5 · Beta mean + 0.5 · *K_h,i* |
| m4 strain | ((F − 1)/9 + (S − 1)/7)/2 from fatigue F and stress S, plus a self-report bias (mean −0.05, sd 0.05) | same formula from observed F and S, plus sensor noise (sd 0.05) |
| m5 expected success | confidence map ± 0.10 for trend, − 0.3 · (m1 − 0.5) | (p_task + m3)/2, p_task from the Random Forest |

**Scales.** One step is one task arrival. A run covers the 518 test tasks of July–December 2023; the 532 tasks of
January–June 2023 are history (training data and seed of the case store and the knowledge graph). Times are in minutes.

## 3. Process overview and scheduling

Tasks are processed in the order of their start time. Each step runs seven stages (Fig. 2 of the article; Algorithm 1;
`sim/model.py`):

1. **Perceive.** The task arrives as a free-text request with a requested operator and the operator's state.
2. **Interpret (Use Case 2).** The reader (LLM, keyword or embedding) returns task type, complexity, knowledge type and
   tools. The five most similar past cases are retrieved; if the best cosine similarity is below θ = 0.85, the AI asks
   one clarification question (5 min), which reveals the true attributes. A validated knowledge item for the task
   pattern is looked up.
3. **Model.** The human builds *M_H* from the true task and own state; the AI builds *M_A* from the task as read. A
   validated item is loaded into *m1* and *m2* of both models (Eq. 10, λ_max = 0.5).
4. **Align.** α = 1 − Σ w_k |M_H,k − M_A,k| with w = (1, 1, 1, 0.5, 2) normalized (Eq. 1). If α < τ = 0.80: if the AI read
   the task differently, the human explains and the AI re-reads (one exchange, 2 min); then up to R_max = 3 DeGroot
   repair rounds (Eq. 2, η_H = η_A = 0.3), 2 min each, until α ≥ τ.
5. **Decide.** With p* = m5 of the aligned *M_A*: if p* < p_min = 0.35, predict up to k_cand = 3 available colleagues
   and reassign if one is better by at least δ_min = 0.10 (5 min). If p* < p_check = 0.55, request an AI quality check;
   the operator relies on it with probability equal to trust *T*.
6. **Execute.** The environment computes the outcome and time for the executing operator (counterfactual for a
   reassigned task). A relied-on check catches a failure with probability ρ = 0.4; a check of work that was fine costs
   3 min.
7. **Update.** Trust (Eq. 4, κ = 0.10), teammate model, *K_h* and *K_a* (Eqs. 5–6), case store, knowledge-graph triples;
   externalize a repaired tacit/implicit episode as a knowledge item (4 min); validate or deprecate items; retrain the
   Random Forest every 50 tasks.

## 4. Design concepts

- **Basic principles.** Team SMMs as overlapping knowledge about task, team and interaction (Cannon-Bowers et al.,
  1993; Scheutz et al., 2017); two-agent linear averaging (DeGroot, 1974) as the repair operator; case-based reasoning
  (Aamodt & Plaza, 1994) for recognizing tasks; trust as a guide to appropriate reliance (Lee & See, 2004).
- **Emergence.** Task success, time, reliance and the content of the knowledge graph emerge from the per-task
  alignment, decisions and outcomes; they are not imposed.
- **Adaptation.** The AI adapts its reliance-relevant quantities after every task (trust, teammate model, case store,
  alignment memory) and retrains the Random Forest every 50 tasks.
- **Objectives.** The AI coordinator aims to raise the expected success of each task through reassignment and checks.
- **Learning.** Random Forest (supervised), Beta posteriors, trust (exponential smoothing), knowledge items (validated
  against observed outcomes).
- **Prediction.** p_task from the Random Forest and m3 from the teammate model and *K_h*.
- **Sensing.** The AI sees only the request and the pre-task columns; it never sees hidden traits or post-task columns
  (enforced by a guard and a test).
- **Interaction.** Explanation, clarification and repair rounds between operator and AI, each with a time cost.
- **Stochasticity.** Noise in the response model, self-report bias, sensor noise, reliance and check success; all draws
  come from seeded generators.
- **Collectives.** None beyond the cell.
- **Observation.** See Section 8 (outputs).

## 5. Initialization

- Random Forest trained on the 532 labeled tasks of January–June 2023 (17 pre-task features; target success = 1,
  failure = 0; 300 trees, minimum leaf size 5, balanced class weights).
- Case store and knowledge graph seeded from the same history; no knowledge item is inserted by hand.
- *K_h,i(0)* = the operator's mean accuracy in the training period / 100; *K_a(0)* = 0.5.
- Trust *T_0* = 0.5; Beta priors (1, 1).
- Seeds: evaluation seeds 1000–1049 for all reported results (E3: 20 per cell; E4 and E7: 3); development seeds 100–149
  for design checks.

## 6. Input data

- `data/smm_task_performance_v2.csv`: 1,050 synthetic tasks of 2023, 20 persistent operators, 27 columns
  (data dictionary in `data/generator/data_dictionary.csv`). Generated by `data/generator/generate_dataset.py
  --seed 2026`; `data/generation_params.json` holds the hidden traits and is read only by the environment.
- `data/task_requests.csv`: one free-text request per task (template grammar with three registers);
  `data/task_requests_heldout.csv`: the same requests written with new vocabulary (E6).
- `llm/outputs/`: precomputed readings of every request by each reader (LLM replies are cached in `llm/cache/`).
- `data/variants/`: the nine E3 datasets (novice share × tacit share).

## 7. Submodels

| Submodel | Equation (article) | Code |
|---|---|---|
| Alignment score and mismatch | Eq. 1 | `sim/smm.py` |
| DeGroot repair and rounds bound | Eqs. 2–3 | `sim/smm.py` |
| Decisions (reassign, check) | Sec. 4.4 | `sim/model.py` |
| Trust update | Eq. 4 | `sim/smm.py` (`update_trust`) |
| AI learning (Random Forest, teammate model) | Sec. 4.5 | `sim/ai_learning.py` |
| Knowledge updates *K_h*, *K_a* | Eqs. 5–6 | `sim/model.py`, `sim/smm.py` |
| Request reading and case retrieval (Use Case 2) | Eqs. 7–9 | `sim/interpret.py`, `llm/` |
| Knowledge graph, externalization, validation, item loading | Eq. 10, Sec. 4.8 | `sim/kg.py` |
| Environment (response model) | Eq. 11, Sec. 4.9 | `sim/environment.py` (structural model shared with `data/generator/generate_dataset.py`) |

**Environment.** A latent score *z* adds the operator's hidden ability, experience, practice, complexity,
communication and collaboration (effect depends on knowledge type), a novice penalty on tacit tasks, focus, stress,
feedback, skill and tool fit, and noise. Accuracy = 65 + 13z; time = base time × exp(−0.15 z_det) with log-normal noise;
P(success) = σ((accuracy − 72)/3.5 − overtime), overtime = 1 if time > 1.2 × base time. A validated item for a tacit
pattern reduces the novice penalty by ε_ext = 0.3 (scenario assumption; E4 varies it down to 0).

**Knowledge items.** Externalized when the knowledge type is tacit or implicit, a repair took place, and the executing
operator is not a novice or the task succeeded. Validated after at least v_min = 3 later tasks of the pattern if the
item's expected success lies within the Wilson interval (z = 1) of the observed success rate widened by v_tol = 0.10;
deprecated when the last 10 tasks contradict it.

## 8. Parameters, outputs and stopping

**Parameters.** All 24 parameters with defaults and the ranges of the sensitivity analysis are listed in Appendix A of
the article and in `configs/default.yaml`. The defaults are design assumptions fixed before the design lock.

**Outputs** (model outputs, not measured psychological constructs): task success (share), minutes per task including
coordination overhead, repair rounds, mismatch rate, AUC of the AI's risk assessment, number of checks and
reassignments, trust calibration error, workload inequality (Gini), knowledge growth of novices, knowledge-graph size,
knowledge items created/validated/deprecated, computation time per decision.

**Stopping.** A run stops after the last test task (December 2023).

## 9. Verification and validation

Verification follows Sargent (2013): the tests in `tests/` (run with `pytest -q`) check, among others, that the repair
follows Eq. 3 and keeps the consensus invariant; that τ = 0 or zero update rates reproduce the model without repair;
that trust converges to the AI's accuracy; that the generator reproduces the dataset exactly; that no post-task column
reaches the AI; that the same seed gives identical logs; and that every knowledge item has a source episode.
Validation uses the held-out regimes (E5), the label-shuffle control (E0) and extreme-condition tests (e.g. ρ = 0).
