# Revised Algorithms 1–3 (pseudocode)

*Draft v0.1, 18 Nov 2026. Must match `ODD_model_specification.md` v0.3 and, once written, the code line for line (R6.9).*

The paper keeps **three algorithms**, with the same order and similar names as the submitted version:

| | Submitted version | Revised version | How much changes |
|---|---|---|---|
| Alg. 1 | Multi-Agent Simulation Algorithm | **Simulation protocol and AI learning** | Large: the degenerate classifier and the 0.9× / +5 rules are removed |
| Alg. 2 | Multi-Agent Simulation for SMM Adaptation | **Human-AI teaming cycle with the SMM knowledge graph** (one task) | Medium: same purpose, now executable |
| Alg. 3 | Cognitive Processing for SMM Alignment | **Cognitive alignment and trust calibration** | Small: same steps; abstract functions made concrete |

## Notation

| Symbol | Meaning |
|---|---|
| H_i, A | Human agent i; AI agent |
| M_H, M_A ∈ [0,1]^5 | Human and AI mental models (task difficulty, knowledge-transfer need, capability, strain, expected success) |
| w | Dimension weights (1, 1, 1, 0.5, 2), normalised |
| d, α = 1 − d | Weighted L1 distance; alignment score |
| τ | Mismatch threshold |
| η_H, η_A | Human and AI update rates in a repair round |
| m* | Aligned shared model (consensus) |
| T_i, κ | Trust of worker i in the AI; trust learning rate |
| K_h, K_a | Human and AI knowledge levels (paper Eq. 1–2 in the form of Eq. 14–15) |
| π | Task pattern (TaskType, Complexity, KnowledgeType) |
| ι | Knowledge item in the SMM knowledge graph; λ_ι is its loading weight |
| θ | Use Case 2 similarity threshold |
| ρ | AI check catch rate |
| ε_ext | Share of the tacit penalty removed by a validated item (scenario assumption) |

---

## Algorithm 1: Simulation protocol and AI learning

```
Input : dataset D (smm_task_performance_v2.csv); hidden traits Θ (environment only);
        parameters P; condition c ∈ {P, B0–B7, ablations}; use case u ∈ {UC1, UC2, UC3}; seed s
Output: per-task log and metrics m

 1  set the random generator to seed s
 2  D_hist ← tasks with start < 1 Jul 2023 ;  D_test ← remaining tasks, ordered by start time
 3  create 20 HumanAgents H_i from D (experience, skill); give Θ to the Environment only
 4  create AIAgent A
    ── AI learning (replaces y_train = [1] and Eq. 21–23) ──
 5  X, y ← pre-task features of D_hist, y = 1[TaskOutcome = Success]       ▷ leakage guard: no post-task columns
 6  A.clf ← RandomForest(300 trees, min leaf 5, balanced).fit(X, y)
 7  for each worker i and task type k:  A.teammate[i,k] ← Beta(1 + successes, 1 + failures) on D_hist
    ── initialisation ──
 8  K_h,i ← normalised S_l = E^ζ · L^η (paper Eq. 16) ;  K_a ← 0.5 ;  T_i ← T_0
 9  SMM-KG ← task, team and situation triples from D_hist ; cases ← D_hist (paper Eq. 29) ; items ← ∅
    ── main loop ──
10  for each task τ_t in D_test do
11      if u = UC3 and start(τ_t) ≥ 1 Oct 2023 then remove the two departed experts from the available workers
12      (outcome_t, log_t) ← TeamingCycle(τ_t)                                ▷ Algorithm 2
13      append log_t to m
14      if t mod 50 = 0 then A.clf ← refit on all completed tasks             ▷ expanding window
15  end for
16  return m
```

The experiment driver runs Algorithm 1 for seeds 0–49 and every condition c.

---

## Algorithm 2: Human-AI teaming cycle with the SMM knowledge graph (one task)

```
Input : task τ (free-text request x, requested worker i, attributes); agents; SMM-KG; P
Output: outcome (success, accuracy, time incl. overhead) and episode log

    ── S1 Perceive ──
 1  overhead ← 0
    ── S2 Interpret (Use Case 2: Eq. 27–28) ──
 2  f ← Interpret(x)                       ▷ I0 keyword (Eq. 27) | I1 embedding | I2 LLM-G1 (JSON, schema-validated)
 3  s ← max over cases c of cos(f, f_c)    ▷ Eq. 28
 4  if s ≥ θ then  C ← the 5 nearest cases                         ▷ known pattern
 5  else           f ← true attributes after one clarification ;  overhead += c_clar ;  C ← ∅
 6  π ← pattern(f) ;  ι ← validated knowledge item of π in SMM-KG (or none)
    ── S3 Model (Alg. 3 lines 8, 13 of the submitted version) ──
 7  M_H ← f_h(row of H_i)                  ▷ complexity, knowledge type, confidence, trend, strain (ODD §5.3)
 8  M_A ← f_a(f, A.clf, A.teammate[i,·], K_h,i, C)
 9  if ι exists then for k ∈ {m1, m5}, X ∈ {H, A}:  M_X,k ← (1 − λ_ι) M_X,k + λ_ι ι_k     ▷ shared explicit knowledge
    ── S4 Align ──
10  (m*, r, d_0) ← Align(M_H, M_A)          ▷ Algorithm 3, part A
11  overhead += r · c_comm
    ── S5 Decide ──
12  p* ← m*_5 ;  executor ← i
13  if p* < p_min then
14      j* ← candidate (up to k_cand available workers) with the highest shared predicted success p̂_j
15      if p̂_j* − p* ≥ δ_min then executor ← j* ;  overhead += c_reassign
16  check ← (p* < p_check) ;  relied ← check and Bernoulli(T_i)
    ── S6 Execute (Environment; no prescribed AI advantage) ──
17  (succ, acc, time) ← Environment(executor, τ, item_used = ι exists, ε_ext)
18  if relied and not succ and Bernoulli(ρ) then succ ← true                 ▷ failure caught by the AI check
19  if relied and succ then overhead += c_check                             ▷ check was not needed
    ── S7 Update ──
20  K_h,executor ← clip(K_h + α(acc/100 − P̄) − β·1[¬succ])                  ▷ Eq. 14
21  K_a ← clip(K_a + γ(A − Ā) − δ·1[AI prediction wrong])                    ▷ Eq. 15 (A = 1 − Brier)
22  update A.teammate[executor, type] with succ
23  CalibrateTrust(T_executor, p_A, succ)                                    ▷ Algorithm 3, part B
24  insert case (x, f, context, outcome) and triples into SMM-KG             ▷ Eq. 29
    ── Knowledge externalization and maintenance (ODD §5.9) ──
25  if KnowledgeType ∈ {Tacit, Implicit} and d_0 > 1 − τ and (executor not Novice or succ) then
26      ι_new ← Externalize(episode)        ▷ LLM-G3 or template; fields checked against the episode record
27      merge ι_new into the item of π (create a candidate if none) ;  overhead += c_ext
28  if ι was used then
29      update uses and successes of ι
30      if ι is a candidate, uses ≥ v_min and WilsonLB(successes, uses) ≥ base(π) − v_tol then validate ι
31      if ι is validated and its success rate over the last 10 uses < base(π) then deprecate ι
32  return (succ, acc, time + overhead), episode log
```

---

## Algorithm 3: Cognitive alignment and trust calibration

The structure of the submitted Algorithm 3 is kept. Each abstract function now has a formula.

```
Part A: Align(M_H, M_A)
Input : M_H, M_A, w, τ, η_H, η_A, R_max
Output: m*, number of repair rounds r, initial distance d_0

 1  d_0 ← Σ_k w_k |M_H,k − M_A,k| ;  α ← 1 − d_0                  ▷ was: α_t = sim(E_H, M_A)
 2  r ← 0
 3  while α < τ and r < R_max do                                   ▷ was: if α_t < τ then mismatch detected
 4      (M_H, M_A) ← (M_H + η_H (M_A − M_H),  M_A + η_A (M_H − M_A))   ▷ simultaneous update; was: C(·), f_a(·)
 5      r ← r + 1 ;  α ← 1 − Σ_k w_k |M_H,k − M_A,k|
 6      (optional) LLM-G2 explains the two largest gap dimensions; logged and scored for faithfulness only
 7  end while
 8  m* ← (M_H + M_A) / 2
 9  record in SMM-KG: (worker, π) mismatch episode with d_0, r and gap dimensions    ▷ was: SMM ← SMM ∪ {M_H, M_A}
10  return m*, r, d_0

Part B: CalibrateTrust(T, p_A, succ)                               ▷ was: T ← update_trust(T, α_t)
11  c ← 1 if (p_A ≥ 0.5) = succ else 0                             ▷ was the AI's risk assessment correct?
12  T ← T + κ (c − T)
13  return T
```

**Properties (cited, not claimed as new):**
1. Repair preserves η_A·M_H + η_H·M_A and converges to (η_A M_H⁰ + η_H M_A⁰)/(η_A + η_H).
2. Each round multiplies the gap by (1 − η_H − η_A), so the number of rounds to reach τ is ⌈ln((1 − τ)/d_0) / ln(1 − η_H − η_A)⌉.
3. τ = 0 gives no repair (no-SMM baseline); η_H = η_A = 0 gives a static SMM.

Properties 1–2 are known for two-agent linear averaging (DeGroot, 1974). For constant AI reliability r, E[T_t] = r + (1 − κ)^t (T_0 − r).

---

## Line mapping: submitted → revised

| Submitted | Problem raised by reviewers | Revised |
|---|---|---|
| Alg. 1 & 2: each CSV row becomes an agent (1,050 agents) | Only 20 real workers | Alg. 1 line 3: 20 persistent workers |
| Alg. 1 & 2: `y_train = [1]`, `fit` on one example | R6.4: no learning | Alg. 1 lines 5–7, 14: labelled training, temporal split, retraining |
| Alg. 1 & 2: AI CT = 0.9 × human; Acc/Eff = human + 5 | R6.3: prescribed benefit | Removed. The AI coordinates and checks; outcomes come from the Environment (Alg. 2 lines 17–19) |
| Alg. 1: probability = random number | Meaningless | Calibrated classifier probability inside M_A (Alg. 2 line 8) |
| Alg. 2: `SMM ← SMM ∪ knowledge(H_i)` | SMM not defined | Typed triples, cases and knowledge items in the SMM-KG (Alg. 2 lines 24–31) |
| Alg. 2: `model.step()` (empty) | Nothing happens | Alg. 2 is the step: S1–S7 |
| Alg. 3 lines 8, 13: f_h, f_a | Abstract | Alg. 2 lines 7–9 (ODD §5.3) |
| Alg. 3 line 14: sim | Abstract | Alg. 3 line 1: α = 1 − weighted L1 distance |
| Alg. 3 lines 15–17: mismatch, C, f_a | Abstract | Alg. 3 lines 3–7: repair rounds with a cost |
| Alg. 3 line 18: `SMM ← SMM ∪ {M_H, M_A}` | Unstructured | Alg. 3 line 9: episode recorded in the SMM-KG |
| Alg. 3 line 22: update_trust | Abstract | Alg. 3 lines 11–12 |
| Alg. 3 lines 25–26: plot and output | — | Moved to the experiment scripts |
| Use Case 2 (Eq. 27–29) | Never implemented | Alg. 2 lines 2–6 and 24 |
