# Model Specification and ODD Protocol
**SMM-HAIT: a computational Shared-Mental-Model testbed for Human-AI teaming in a smart-factory cell**

*Draft v0.9 (19 Nov 2026: Use Case 2 reader of the proposed model = Gemma 4 12B (G1, precomputed), chosen from E6 incl. the held-out-wording test. v0.8, 18 Nov 2026; E3 and E7 specified; pre-lock decisions: λ_mem = κ, B2 definition, K_h(0) from accuracy, flat-store ablation; Use Case 3 dropped; AI expected success combines task and team model (§5.3); knowledge-graph design review K1–K3 and seed separation; adds the knowledge-modelling layer §5.9 and the use-case table §1.4), for co-author approval.*
*Reporting standard: ODD, second update (Grimm et al., 2020). V&V framework: Sargent (2013).*

> **Purpose of this document.** This document fixes what will be implemented before any code is written. That way the paper, the pseudocode and the code describe exactly the same model (R6.9). All parameter values listed here are defaults; Section 7 says which ones are swept.
> **What is preserved from the submitted paper.**
> - Human and AI agents in Mesa.
> - The knowledge update of Eq. 1–2 (in the baseline-relative form of Eq. 14–15).
> - The SMM repository.
> - The perception → cognitive processing → mismatch detection → alignment → trust loop of Fig. 6 / Algorithm 3.
> - Use Case 1 (knowledge type) and Use Case 2 (a new task is inserted, similarity ≥ θ).
> - The synthetic dataset schema.
>
> **What changes.** Every abstract function (f, g, φ, ψ, C, f_h, f_a, sim, update_trust) gets a concrete, computable definition. The prescribed rules (AI time = 0.9 × human time; AI accuracy and efficiency = human + 5; y_train = [1]; probability = rand()) are removed.

---

## 0. Contributions this model must support

| ID | Contribution | Where in this spec |
|---|---|---|
| **C1** | **A knowledge-structured SMM with tacit-to-explicit externalization.** The SMM is a typed knowledge graph (SMM-KG) organised into four components (task, team, situation, interaction), with provenance and a knowledge status (tacit vs explicit) on every item. Alignment episodes on tacit/implicit tasks are externalized by the LLM into validated, reusable knowledge items (SECI-inspired, Nonaka & Takeuchi 1995). These items are retrieved by both agents, they are maintained (validated or deprecated), and their effect on later mismatch, communication cost and novice performance is **measured**. The paper's KnowledgeType parameter becomes a computational variable; in the submitted Use Case 1 it was "not used directly for computations". Must be cited and contrasted: GenAI-SECI (2026), LLM-based manufacturing knowledge graphs (McGowan & Goucher-Lambert), and the Teaming.AI knowledge-graph work (Haindl et al. 2022; PMC11586345, 2024). | §5.9 |
| **C2** | **A computable SMM alignment mechanism for human-AI teams.** Mismatch detection over typed SMM dimensions (task, teammate, state, outcome) is coupled to communication cost and to the allocation/check decision. The pairwise update itself is a standard linear-averaging (DeGroot-type) consensus step and is **cited, not claimed**. What is new is its use as an SMM repair operator, with a cost bound tied to τ and a knowledge-type-dependent payoff (Propositions 1–3). Related measures that must be cited and contrasted: robot mental-model convergence in cross-training (Nikolaidis et al., IJRR 2015), the LLM-team "Alignment Factor" (2025 preprint), DASH (2025), and After-Action Review alignment (refs [21], [22]). | §5.4, §5.6 |
| **C3** | **A language-grounded SMM.** A generative LLM (i) turns free-text task requests into the SMM representation (Use Case 2), (ii) explains mismatches faithfully, and (iii) externalizes alignment episodes into knowledge items (C1). Each role is evaluated against keyword (Eq. 27–28), embedding or template baselines. | §5.2, §5.8, §5.9, §8.3 |
| **C4** | **A regime map of when a dynamic, knowledge-structured SMM helps** (and when it does not), measured against no-SMM, static-SMM and literature baselines, with ablations, sensitivity analysis and effect sizes. | §8 |
| **C5** | **An open, ODD-documented, verified testbed.** It includes the dataset generator, the simulator, seeds and logs. | §9, §10 |


### 0.1 Prior-art check (web search, 17 Nov 2026; not exhaustive, so a Scopus / Web of Science check is still needed)

| Closest prior work | What it already does | What it does not do (our gap) |
|---|---|---|
| Haindl, Buchgeher, Khan, Moser (ICSE-NIER 2022, arXiv 2201.04876) | Proposes knowledge graphs to formalise SMMs in smart manufacturing (architecture vision) | No computable alignment, no simulation, no evaluation. **Co-authors' own work: cite it and position this paper as its operationalisation** |
| Teaming.AI knowledge-graph paper (Frontiers in AI 2024, doi 10.3389/frai.2024.1247712) | Knowledge graph as a coordination artifact holding the SMM in Industry 5.0; quality-inspection use case | States that the dynamic execution of processes is not stored in the graph; no mismatch or externalization dynamics; no quantitative ablation |
| Human-centred KG for Industry 5.0 (Applied Sciences 2024, doi 10.3390/app14083398); CAMO ontology | Ontologies of operators, robots and working conditions | No SMM alignment, no tacit/explicit dynamics |
| GenAI-SECI (arXiv 2603.21866, 2026); "Unveiling the Unspoken" (2025) | Conceptual frameworks in which GenAI supports externalization of tacit knowledge | Conceptual only; no team simulation, no SMM, no measured effect |
| ABMs of tacit knowledge transfer (Li et al. 2019; Ramadhan et al. 2018) | Simulate human-to-human tacit knowledge transfer (trust, formal vs informal channels) | No AI teammate, no SMM, no LLM, no manufacturing allocation |
| Nikolaidis et al. (IJRR 2015) | Robot mental-model convergence metric in cross-training | Single human-robot pair; no knowledge graph, no externalization, no LLM |
| DASH (arXiv 2512.18616, 2025) | SMM with trust scores and verification of task outcomes | Defence domain; no tacit/explicit knowledge, no externalization |
| LLM discrepancy detection (SIGDIAL 2026, "LLMs and their Limited Theory of Mind") | LLMs infer mental-model traces from dialogue and detect discrepancies; finds them limited | Supports our design choice: mismatch is detected **numerically** (§5.4), and the LLM only writes items that are validated against the record |
| DeGroot (1974) | Linear-averaging consensus | Source of Propositions 1–2 (cited, not claimed) |

**Defensible novelty statement for the paper.** To our knowledge, no prior work provides an *executable* SMM knowledge graph in which (i) human-AI mismatch is detected and repaired numerically, (ii) repaired episodes on tacit/implicit tasks are externalized by an LLM into validated and maintained explicit knowledge, and (iii) the effect of each component is quantified by ablation in a verified, ODD-documented agent-based model of a manufacturing cell. The contribution is an **integration plus operationalisation and measurement**, not a new consensus theory.

---

## 1. Purpose and patterns

### 1.1 Purpose
The model answers four research questions:
- **RQ1.** In a manufacturing cell where an AI coordinator supports human operators in **task allocation and quality-risk checking**, does maintaining an explicit, dynamically aligned SMM improve team outcomes? The outcomes are task success, completion time, and appropriate reliance on the AI. The comparison is against (a) no shared model, (b) a static shared model, and (c) existing coordination approaches.
- **RQ2.** How does the benefit depend on knowledge type (tacit, implicit, explicit), workforce experience, task complexity and AI reliability?
- **RQ3.** What does alignment cost in communication, and how does that cost scale with team size?
- **RQ4.** Can a generative LLM ground free-text task requests in the SMM accurately enough to replace hand-built keyword features?
- **RQ5.** Does externalizing tacit knowledge from alignment episodes into a shared knowledge graph reduce later mismatch and communication cost, and under what conditions does it improve novice performance on tacit tasks?

### 1.2 Target tasks (answers R4.3)
The cell runs three task families. They map to the dataset's `TaskType` as follows:

| TaskType | Concrete smart-factory task | Typical knowledge |
|---|---|---|
| Physical | Collaborative **assembly** of a sub-module | Tacit-heavy (feel, fit, sequence) |
| Cognitive | **Quality inspection** / defect classification, CNC parameter check | Explicit-heavy (standards, tolerances) |
| Mixed | **Machine setup / changeover** | Mixed |

For every incoming task, the human-AI team makes two **decisions**:
1. **Allocation.** Keep the task with the requested operator, or reassign it to another available operator.
2. **Decision support.** Request an AI quality-risk check (an AI-assisted inspection of the work), or proceed without one.

These are the only decisions in the model. The AI does **not** physically perform tasks. This removes the "AI is 10% faster" assumption entirely.

### 1.3 Patterns used for evaluation (pattern-oriented modelling)
The model must reproduce these stylised facts before its results are interpreted:
- **P1.** Power-law/exponential learning curves for novices.
- **P2.** Success falls with complexity and rises with experience.
- **P3.** Communication helps more for tacit than for explicit knowledge.
- **P4.** Trust that is not updated leads to over- or under-reliance when AI reliability changes (Lee & See, 2004).
- **P5.** Communication overhead grows with team size.
- **P6.** Knowledge-base growth saturates: new items are frequent early and rare once common patterns are covered (a diminishing-returns curve).


### 1.4 Use cases and their originality

| Use case | Question | Status in the submitted paper | Closest published work (must be cited) | What is new here |
|---|---|---|---|---|
| **UC1: Knowledge type and teaming** | How does the benefit of a dynamic SMM depend on whether a task relies on tacit, implicit or explicit knowledge? | Framed around the Teaming.AI platform; KnowledgeType "not used directly for computations". The platform text must be rewritten in our own words (its source is unconfirmed) | General SMM and knowledge-management literature; Teaming.AI papers as background | KnowledgeType becomes computational (moderates teaming effect, m2, externalization). Measured as a regime map (E3) |
| **UC2: A new task is inserted** | When an unfamiliar task arrives, can the team recognise it from past cases, and does an LLM interpret free-text requests better than keywords? | Present (Eq. 27–29, Fig. 8) but never implemented in code | **Case-based reasoning** (retrieve–reuse–revise–retain; Aamodt & Plaza, 1994); embedding-based case retrieval in smart factories (ICCBR 2025) | Retrieval is placed inside the SMM, with an LLM interpreter (G1) and a human clarification loop. Keyword vs embedding vs LLM evaluated (E6). The retrieval idea itself is CBR and is cited, not claimed |

**Use Case 3 (expert departure): dropped on 18 Nov 2026.** It was explored on development seeds. In this synthetic environment the departure of two experts produced no measurable loss of task success, because the generator contains no mechanism through which other workers depend on the experts' presence. Adding such a mechanism would be an assumption that produces the result it is meant to test, so the use case was removed. The code is kept and tested (`use_case_3.active: false`), but it is not part of the results. The paper mentions this in its limitations.

---

## 2. Entities, state variables and scales

### 2.1 Entities

| Entity | Count | Role |
|---|---|---|
| `HumanAgent` H_i | 20 (from dataset; 20–200 in the scaling study) | Executes tasks; holds a mental model M_H, knowledge K_h and trust T |
| `AIAgent` A | 1 coordinator | Predicts risk; holds a teammate model and a mental model M_A; knowledge K_a |
| `SMMRepository` (SMM-KG) | 1 | Typed knowledge graph: task, team, situation and interaction knowledge, cases and knowledge items (§5.9) |
| `Task` τ_t | 1,050 (one per dataset row) | Arrives at TaskStartTime with attributes and a free-text request |
| `Environment` | 1 | Hidden structural performance model (the "workforce digital twin") that produces outcomes |

### 2.2 State variables

**HumanAgent H_i**

| Variable | Type / range | Source |
|---|---|---|
| `id`, `experience` | {Novice, Intermediate, Expert}, fixed | Dataset `HumanID`, `ExperienceLevel` |
| `skill` | {Technical, Problem-Solving, none}, fixed | `SkillLevel` |
| `ability`, `learn_k`, `comm_prop`, `motivation_base`, `stress_trait` | real, **hidden** (environment only) | `generation_params.json` |
| `n_practice` | int ≥ 0 | Number of tasks executed so far (drives learning) |
| `fatigue`, `stress`, `motivation` | 1–10, 1–8, 1–10 | Dataset row for the requested worker; the generator's state equations for a reassigned worker |
| `confidence` | {Low, Medium, High} | `ConfidenceLevel` |
| `K_h` | [0, 1] | Eq. 14 (paper), see §5.7 |
| `M_H` | [0,1]^5 | Human mental model, §5.3 |
| `T` | [0, 1] | Trust in the AI, §5.6 |

**AIAgent A**

| Variable | Type | Description |
|---|---|---|
| `clf` | RandomForest (300 trees, min_samples_leaf = 5, balanced classes) | Predicts P(success) from **pre-task** features only |
| `teammate[i, type]` | Beta(a, b) | Bayesian per-worker × task-type success model |
| `M_A` | [0,1]^5 | AI mental model, §5.3 |
| `K_a` | [0,1] | Eq. 15 (paper): AI knowledge = accumulated calibration quality |
| `interpreter` | keyword (Eq. 27) / embedding / LLM; **final: Gemma 4 12B** (same reader for every condition; E7 timing uses keyword) | Converts a task request into SMM features |

**SMMRepository**

| Variable | Description |
|---|---|
| `graph` | Typed multigraph of (subject, relation, object, value, provenance, timestamp, confidence) triples, organised into the four SMM components (§5.9) |
| `cases` | Case nodes (task text, feature vector f, context, outcome); paper Eq. 29 |
| `items` | Knowledge items ι = (pattern, content, fields, status ∈ {candidate, validated, deprecated}, knowledge status ∈ {tacit, explicit}, source episode, uses, successes) |
| `team_state` | Last aligned shared vector m* per worker |
| `log` | Every alignment episode: initial distance, rounds, final distance, gap dimensions, whether it was externalized |

### 2.3 Scales
- **Time.** One step is one task arrival, processed in TaskStartTime order (event-driven replay of the 2023 schedule). Durations are in minutes.
- **Space.** Not modelled. The cell is one location.

---

## 3. Process overview and scheduling

Each step uses `mesa.time.StagedActivation` with the seven stages below, in the same order for every task:

```
for each task τ_t in time order (test period):
  S1 PERCEIVE   : task arrives with free-text request x_t; requested worker H_i; context
  S2 INTERPRET  : AI interprets x_t → f_t   (keyword | embedding | LLM)              [Use Case 2]
                  retrieve most similar SMM cases; if max sim < θ → clarification round
                  query SMM-KG for validated knowledge items of the task pattern π_t  [§5.9]
  S3 MODEL      : human builds M_H = f_h(...) ; AI builds M_A = f_a(...)              [Alg.3 l.8,13]
                  both load the retrieved item's fields (shared explicit knowledge)
  S4 ALIGN      : α_t = sim(M_H, M_A); while α_t < τ and r < R_max: repair round     [Alg.3 l.14-17]
                  consensus m* ; LLM explanation of the mismatch (optional)
  S5 DECIDE     : allocation (keep / reassign) and AI check (yes / no) from m* and trust T
  S6 EXECUTE    : environment samples outcome, accuracy and time for the executing worker;
                  AI check catches a failure with probability ρ if the human relies on it
  S7 UPDATE     : K_h, K_a (Eq. 14–15), teammate Beta posterior, trust T, SMM-KG triples and cases,
                  externalization of eligible episodes → candidate item; item validation / deprecation  [§5.9]
                  periodic retraining of clf (every 50 tasks, expanding window)
```

- **Order of agents.** Only the requested worker and up to `k_cand = 3` candidate workers act in a step. Candidate order is shuffled with the run seed.
- **Stopping.** The run stops when all test-period tasks are processed (≈ 525 tasks, July–December 2023).
- **Replications.** 50 independent seeds per configuration: **evaluation seeds 1000–1049**, used only after the design lock. Design checks use development seeds 100–149; seeds 0–9 were used in exploratory runs before 18 Nov 2026.

---

## 4. Design concepts

| Concept | In this model |
|---|---|
| **Basic principle** | A team performs better when members' expectations about task, teammate and state agree, but agreement costs communication (Cannon-Bowers & Salas; Scheutz et al., 2017). The model makes both sides of this trade-off explicit. |
| **Emergence** | Team success, communication load, workload distribution across workers, novice learning trajectories, trust calibration |
| **Adaptation** | Allocation and check decisions; reliance on AI via trust |
| **Objectives** | Maximise expected task success net of communication and reassignment cost |
| **Learning** | Humans learn through practice (environment). The AI learns through classifier retraining and Bayesian teammate updates. Trust learns from consistency. |
| **Prediction** | The AI predicts P(success); humans predict it from confidence and self-state |
| **Sensing** | Humans see the true task attributes. The AI sees only the text request (interpreted) and observable columns, never the hidden traits. |
| **Interaction** | Alignment rounds (communication), clarification requests, AI advice |
| **Stochasticity** | Environment noise, the AI check's catch event, reliance (Bernoulli(T)), candidate shuffling, LLM paraphrase sampling. All are seeded. |
| **Collectives** | The team SMM, held as a shared knowledge graph whose explicit part grows through externalization |
| **Observation** | See §6 (output measures) |

---

## 5. Submodels

### 5.1 Environment (the response model; answers R6.3)
Outcomes are **not** prescribed. They come from the same structural model that generated the dataset (`dataset/generator/generate_dataset.py`). The hidden worker traits are loaded from `generation_params.json`. For the executing worker *i* on task *t*:

```
z = ability_i + exp_effect + practice(n_i) + complexity_effect
    + β_comm(KT)·comm + β_collab(KT)·collab + focus + stress + feedback + skill/tool fit + ε
accuracy = 65 + 13 z ;  time = base(cx) · exp(−0.15 z) · LN(0, 0.15)
P(success) = σ((accuracy − 72)/3.5 − overtime)
```

- **Reassignment.** If a task is reassigned, its outcome is computed **counterfactually** for the new worker, with that worker's own practice count and state.
- **Learning.** Practice increments the executing worker's `n_practice`, so allocation affects who learns. This creates a real trade-off: always assigning hard tasks to experts deprives novices of practice.
- **Limitation, stated in the paper.** The environment and the dataset share one set of assumptions, so the results hold *under those assumptions*.
- **Information barrier.** The AI never sees `z`, `ability` or the β coefficients. It must learn from logged data.
- **Knowledge-item channel.** If a validated item for a tacit/implicit pattern is loaded (§5.9c), the executing worker's tacit penalty and the novice-tacit penalty are multiplied by (1 − ε_ext). ε_ext is a swept scenario assumption, and every result is reported at ε_ext = 0 as well.

### 5.2 Task interpretation and Use Case 2 (Eq. 27–29; C3)
Each task carries a free-text request x_t, produced from its dataset row by a hand-written template grammar. The grammar has three registers (formal work order, operator shorthand, incomplete request) and synonym lists. Attributes are dropped with probability 0.2. The row is the ground truth.

The interpreter returns f_t ∈ [0,1]^d with the fields task type, complexity, knowledge type, tools, required skill. Three interpreters are compared:

| Interpreter | Method |
|---|---|
| I0 keyword (paper Eq. 27) | Keyword counts → L2-normalised vector |
| I1 embedding | Sentence-embedding of x_t; nearest-prototype per field |
| I2 LLM (generative) | LLM with a JSON schema (structured output) returns the fields plus a confidence per field |

- **Retrieval (paper Eq. 28).** Compute s_t = max_c cos(f_t, f_c) over SMM cases.
- **Known / unknown.** If s_t ≥ θ, the pattern is known: the k = 5 nearest cases' outcomes enter M_A. Otherwise the AI asks one clarification question. This costs c_clar minutes and reveals the true attributes.
- **Storage (paper Eq. 29).** After execution, (x_t, f_t, context, outcome) is appended to the case store.

### 5.3 Mental-model representation (answers R6.6)
Both agents hold a 5-dimensional mental model over the same shared dimensions (task, teammate, state and outcome components of an SMM):

| Dim | Meaning | Human M_H (from row) | AI M_A |
|---|---|---|---|
| m1 | Task difficulty | Complexity: Easy 0.2, Medium 0.5, Hard 0.8 | From interpreted f_t |
| m2 | Knowledge-transfer need | KnowledgeType: Explicit 0, Implicit 0.5, Tacit 1 | From interpreted f_t |
| m3 | Worker capability for this task type | Self-view: (Confidence: L 0.3, M 0.55, H 0.8 + Trend ±0.1) | Teammate Beta posterior mean, blended 0.5/0.5 with K_h |
| m4 | Current strain (workload) | ((Fatigue − 1)/9 + (Stress − 1)/7)/2 + self-report bias b_i ~ N(−0.05, 0.05) | Same formula from observed columns + sensor noise N(0, 0.05) |
| m5 | Expected success | Confidence map (as m3) adjusted by −0.3·(m1 − 0.5) | (p_task + m3) / 2, where p_task = clf P(success) for the task **as read**, averaged with the retrieved-case success rate if the pattern is known. *Revised 18 Nov 2026 after development runs: before, the AI's team model (m3) reached no decision, an inconsistency recorded in step 3. Equal weights, no fitted parameter.* |

This defines **f_h** and **f_a** of Algorithm 3. Weights are w = (1, 1, 1, 0.5, 2), normalised so they sum to 1.

**How the paper's variables map to numbers:**
- tacit knowledge → m2 and β(KT);
- workload → m4;
- stress → m4 and the environment;
- feedback → FeedbackResponseTime in the environment, plus the trust update.

### 5.4 Alignment, mismatch detection and repair (Alg. 3 lines 14–17; C2)
**Alignment score** (the `sim` of Algorithm 3):

  α_t = 1 − d_t,  where d_t = Σ_k w_k |M_H,k − M_A,k|  ∈ [0, 1]

- **Mismatch.** A mismatch is detected when α_t < τ.
- **Repair round.** This is the cognitive-processing operator C and the feedback maps φ, ψ of Eq. 5–6:

  M_H ← M_H + η_H (M_A − M_H)  M_A ← M_A + η_A (M_H − M_A)

  Each round costs c_comm minutes, and at most R_max rounds are run. The **consensus** m* is the mean of the two final models.

**Proposition 1 (invariant consensus).** The quantity η_A·M_H + η_H·M_A does not change under a repair round. Repeated repair therefore converges to

  m* = (η_A M_H⁰ + η_H M_A⁰) / (η_A + η_H).

The update rates act as **epistemic authority**: the agent that updates less pulls the consensus toward itself.

**Proposition 2 (geometric convergence and cost bound).** For 0 < η_H + η_A ≤ 1, each round multiplies the gap by (1 − η_H − η_A). So

  d_r = (1 − η_H − η_A)^r d_0,

and the number of rounds needed to reach α ≥ τ is

  r* = ⌈ ln((1 − τ)/d_0) / ln(1 − η_H − η_A) ⌉.

The communication cost per task is therefore bounded by c_comm · min(r*, R_max).

**Proposition 3 (reduction).** τ = 0 means no repair is ever triggered. η_H = η_A = 0 means a static SMM. Both reduce the model *exactly* to the corresponding baselines under the same seed. These two cases double as verification tests (§9.1).

*(Proofs are one-line algebra. They will go in an appendix. Propositions 1–2 are known properties of two-agent linear averaging (DeGroot, 1974, JASA 69:118–121); the paper must present them as properties inherited from that model, not as new theorems.)*

### 5.5 Decision submodel
Let p* = m*_5, the aligned expected success.
- **Allocation.** If p* < p_min, the task is reassigned to the candidate with the highest shared predicted success, provided the gain exceeds δ_min = 0.10. This costs c_reassign minutes. Otherwise the task stays with the requested worker.
- **AI check.** A check is requested if p* < p_check. The human **relies** on the check with probability T, the current trust.
- **Check effect.** If the check runs and the outcome would have been a failure, the failure is caught and corrected with probability ρ. This is a scenario parameter (AI reliability), swept 0–0.8. A false-alarm check on a success costs c_check minutes.

### 5.6 Trust update (`update_trust` of Alg. 3, line 22)
After each executed task:

  T ← T + κ (c_t − T)

Here c_t = 1 if the AI's risk assessment was correct and 0 otherwise. A correct assessment means p_A ≥ 0.5 for an actual success, or p_A < 0.5 for an actual failure.

- **Property.** If AI accuracy is stationary at r, then E[T_t] = r + (1 − κ)^t (T_0 − r), so trust is calibrated in expectation.
- **Trust calibration error.** TCE = |T − r_window|, where r_window is accuracy over the last 50 tasks.

### 5.7 Knowledge updates (paper Eq. 1–2 in the baseline-relative form of Eq. 14–15)

  K_h,i(t) = clip[0,1]( K_h,i(t−1) + α (P_i(t) − P̄_i(t)) − β E_i(t) )
  K_a(t)  = clip[0,1]( K_a(t−1) + γ (A(t) − Ā(t)) − δ E_a(t) )

- **Human terms.** P = accuracy/100, P̄ = the worker's running mean, E = 1 if the task failed.
- **AI terms.** A = 1 − Brier score of the prediction on this task, Ā = running mean, E_a = 1 if the prediction was wrong.
- **Initial values.** K_h(0) = the worker's mean accuracy in the training period / 100, in the units Eq. 14 updates. *Decided 18 Nov 2026; replaces paper Eq. 16 (S_l = E^ζ · L^η): in the data LearningCurve is learning speed, highest for novices, so Eq. 16 gave experts the lowest starting knowledge (Expert 0.43, Intermediate 0.77, Novice 0.50).* K_a(0) = 0.5.
- **Role in the model.** K_h feeds m3 of the AI model, so Eq. 1 is **functional**, not decorative.

### 5.8 Generative-AI component (answers R6.2; C3)

| Role | Input → output | Evaluation |
|---|---|---|
| **G1 Task interpreter** | Free text x_t → JSON SMM features plus per-field confidence | Field accuracy / macro-F1 against the row ground truth; Use Case 2 known/unknown accuracy; downstream team metrics (I0 vs I1 vs I2) |
| **G2 Mismatch explainer** | Gap vector (M_H − M_A), dimension names, task → short operator-facing explanation plus the list of dimensions it addresses | **Faithfulness** = overlap of the cited dimensions with the true top-2 gap dimensions; length; hallucinated-attribute rate |
| **G3 Knowledge externalizer** | Structured alignment-episode record (pattern, initial M_H and M_A, gap dimensions, consensus m*, outcome, executor experience) → knowledge item: short operator-facing text plus JSON fields (pattern, expected difficulty, expected risk, key cue, recommended action ∈ {proceed, check, pair with expert}) | **Field fidelity**: JSON fields match the episode record (exact or within ±0.05). **Hallucination rate**: claims not supported by the record. **Usefulness**: measured downstream through §5.9 metrics, compared with a template externalizer (ablation) |

- **Models.**
  - **Decision (18 Nov 2026, Option B):** two open-weight families, both Apache-2.0 licensed, served locally (Ollama or llama.cpp) on the lab GPU (RTX 5090, 32 GB) with pinned version digests.
  - Primary: **Qwen3.6 27B** (April 2026). Thinking mode disabled for structured extraction.
  - Second family and size study: **Gemma 4 E4B, 12B and 31B**. All are one generation, so the size effect is not confounded with model generation.
  - Non-LLM baselines: keyword features (paper Eq. 27), a sentence-embedding model (to be confirmed on the server), and a template externalizer.
  - Decoding: temperature 0 and a fixed seed for the open-weight models. The licenses are to be re-checked on the official model cards before submission.
- **Reproducibility.**
  - Prompts are frozen.
  - Responses are cached by a hash of (text, model, prompt version), and every request and response is logged and released.
  - 5 repeats on a 100-task subset estimate run-to-run variance.
- **What the LLM is *not* used for.** The LLM is **not** used as a simulated human. G2 does not change agent behaviour in the main experiments; it is evaluated only for faithfulness. G3 affects behaviour **only through the JSON fields** it writes into the SMM-KG, and those fields are checked against the episode record before storage (an unsupported field is rejected). This keeps the main results free of unvalidated LLM-behaviour assumptions.

### 5.9 Knowledge modelling layer: SMM knowledge graph and externalization (C1)

**Why this layer exists.** The paper's title promises knowledge modelling, and its central concept is the distinction between tacit and explicit knowledge. In the submitted version, the SMM was an unstructured set (`SMM ← SMM ∪ …`) and KnowledgeType was only a label. This layer gives the SMM a schema, and it gives the tacit/explicit distinction a computational role.

**(a) Schema.** The four SMM components follow Cannon-Bowers, Salas & Converse (1993) and Scheutz et al. (2017). Every triple carries provenance (human, AI or LLM), a timestamp and a confidence.

| Component | Nodes | Relations (value) | Filled by |
|---|---|---|---|
| Task model | TaskPattern π = (TaskType, Complexity, KnowledgeType), Tool | π –requires→ KnowledgeType; π –hasDifficulty→ [0,1]; π –hasRisk→ [0,1]; π –uses→ Tool | Interpreter (§5.2), case outcomes |
| Team model | Worker, TaskType | Worker –capableOf→ TaskType (Beta mean, n); Worker –hasExperience→ level; Worker –hasKnowledge→ K_h | Teammate model, Eq. 14 |
| Situation model | Worker, Shift | Worker –currentStrain→ m4 (time-stamped) | §5.3 |
| Interaction model | Worker, AI, TaskPattern | Worker –trusts→ AI (T); (Worker, π) –mismatchRate→ [0,1]; Item –derivedFrom→ Episode | Trust update, alignment log |
| Cases and items | Case (paper Eq. 29), KnowledgeItem ι | Case –instanceOf→ π; ι –about→ π; ι –status→ {candidate, validated, deprecated} | Use Case 2, G3 |

**(b) Externalization (tacit → explicit).**
- **Trigger.** An alignment episode is eligible when (i) the task's KnowledgeType ∈ {Tacit, Implicit}, (ii) a mismatch occurred (α_t⁰ < τ), and (iii) the executor is Intermediate or Expert, or the task succeeded after repair. These are the situations in which know-how was actually exchanged.
- **Action.** G3 (or the template externalizer in the ablation) writes a **candidate** knowledge item ι for pattern π from the episode record. This costs c_ext minutes of documentation time.
- **Merging.** If π already has a candidate or validated item, the new episode updates that item's fields by a running mean instead of creating a duplicate.

**(c) Use (combination and internalization).** *Revised by design review K1 (18 Nov 2026).* When a task of pattern π arrives and π has a **validated** item ι, both agents load ι's fields into the **task-model dimensions only**:

  M_X,k ← (1 − λ_ι) M_X,k + λ_ι ι_k,  for k ∈ {m1 difficulty, m2 knowledge-transfer need}, X ∈ {H, A}

The item does **not** change m5 (expected success): an item is task knowledge, while a worker's expected success belongs to the team model (Cannon-Bowers et al. 1993; Scheutz et al. 2017). λ_ι = c_ι · λ_max, where c_ι = 1 for a validated item (only validated items are loaded, and validation is the evidence for the item). The symbol ι denotes a knowledge item; κ is reserved for the trust learning rate (§5.6). The item's recommended `action` is documentation only (shown in its text and the RDF export); no decision reads it (K3).
- **Mechanism (no new assumption).** Both agents move toward the same shared explicit value, so the initial distance d_0 shrinks, and with it the number of repair rounds (Proposition 2). This effect follows from the model's own equations.
- **Performance channel (explicit scenario assumption, swept).** A validated item for a tacit pattern also reduces the environment's tacit-knowledge penalty for the executing worker by a fraction ε_ext (e.g., a novice reads the expert's documented cue). ε_ext is **not** estimated from data. It is swept over 0–1, and every result is reported **including ε_ext = 0**, so that any benefit through this channel is shown as conditional on this assumption.

**(d) Maintenance (knowledge quality).**
- **Validation (K2, 18 Nov 2026).** An item claims the pattern's expected success rate (running mean of the consensus m5 over its episodes). After ≥ v_min = 3 later tasks of the pattern, the item is validated when the claim is **consistent with experience**, i.e. it lies within the Wilson interval (z = 1) of the observed success rate, widened by v_tol = 0.10. *(Replaces the earlier rule, which compared the pattern's success with its training baseline and therefore tested the pattern, not the item.)*
- **Deprecation (K2).** A validated item is deprecated when, over the last 10 tasks of its pattern, the claim falls outside the widened Wilson interval of the recent success rate. Agents then stop loading it.
- **No item is ever hand-inserted.** All knowledge in the KG comes from simulated episodes.

**(e) Knowledge-modelling outputs** (also listed in §6.3):
- KG size, and items created, validated and deprecated over time (pattern P6);
- **coverage**: the share of tacit/implicit tasks whose pattern has a validated item;
- **externalization yield**: validated items per eligible episode;
- **mismatch reduction**: d_0 and repair rounds on a pattern before vs after its item was validated (within-pattern comparison);
- novice success on tacit tasks with vs without an available item;
- item precision: validated items / items created.

**Feasibility check (17 Nov 2026).** In `smm_task_performance_v2.csv` the test period (Jul–Dec 2023) contains 18 tacit/implicit patterns, with a median of 21 tasks each. That is enough repetition for items to be created, validated and reused within one run.

**Implementation.** `networkx.MultiDiGraph` with typed node and edge attributes, plus an export to RDF/Turtle for release, so the knowledge graph can be inspected with standard tools.

---

## 6. Input data, initialisation and outputs

### 6.1 Input data
- `dataset/smm_task_performance_v2.csv`: 1,050 tasks, 27 columns.
- `dataset/generation_params.json`: hidden worker traits, used by the environment only.

**Split**
- **Training / history:** tasks Jan–Jun 2023 (≈ 525). Used to train `clf`, initialise the teammate posteriors and seed the SMM case store.
- **Simulation / test:** tasks Jul–Dec 2023 (≈ 525).
- **Held-out regimes (answers R6.8):**
  - **H1 unseen workers.** 4 workers are excluded from training (5-fold by worker).
  - **H2 unseen difficulty.** Train on Easy/Medium, test on Hard.
  - **H3 AI-reliability shift.** ρ drops from 0.6 to 0.2 at mid-run (P4).

**Leakage rule.** `clf` uses pre-task features only. It never uses Accuracy, Efficiency, CompletionTime, TaskEndTime or SatisfactionLevel (see `dataset/generator/data_dictionary.csv`).

### 6.2 Initialisation

| Variable | Initial value |
|---|---|
| T_0 | 0.5 |
| K_a(0) | 0.5 |
| K_h(0) | Training-period mean accuracy / 100 (§5.7) |
| Teammate Beta(a, b) | Fitted from training-period successes per worker × task type, with prior Beta(1, 1) |
| SMM case store | Training-period cases |
| SMM-KG | Task, team and situation triples from the training period; **no knowledge items** (all items must be externalized during the run) |
| Seeds | Evaluation 1000–1049; development 100–149 |

### 6.3 Output measures (all are model outputs, not measured psychological constructs; R6.8)

| Measure | Definition |
|---|---|
| Team success rate | Share of test tasks with Success |
| Mean completion time | Including communication, clarification and reassignment overhead |
| Communication load | Repair rounds per task; minutes per task |
| Alignment α_t, mismatch rate | Before and after repair |
| Appropriate reliance | Share of checks relied on when the AI was right, plus checks ignored when the AI was wrong |
| Trust calibration error | §5.6 |
| Workload balance | Gini coefficient of tasks per worker |
| Novice learning | Mean K_h and Δaccuracy of novices over the run |
| AI calibration | Brier score and AUC of `clf` on test tasks |
| Knowledge modelling (C1) | KG size; items created, validated and deprecated; coverage; externalization yield; within-pattern mismatch reduction; novice tacit-task success with vs without item; item precision (§5.9e) |
| Engineering cost (R4.11) | Wall-clock per decision; LLM latency and tokens; SMM-KG size and query time; scaling 20 → 200 workers |

---

## 7. Parameters

| Symbol | Meaning | Default | Sensitivity range |
|---|---|---|---|
| τ | Mismatch threshold | 0.80 | 0 – 0.95 |
| η_H, η_A | Human / AI update rates | 0.3, 0.3 | 0 – 0.6 (η_H + η_A ≤ 1) |
| R_max | Max repair rounds | 3 | 1 – 5 |
| c_comm | Minutes per repair round | 2 | 0.5 – 5 |
| θ | Use Case 2 similarity threshold | 0.85 | 0.5 – 0.99 |
| c_clar | Clarification cost (minutes) | 5 | 1 – 10 |
| κ | Trust learning rate | 0.10 | 0.01 – 0.5 |
| T_0 | Initial trust | 0.5 | 0.1 – 0.9 |
| p_min, p_check | Reassign / check thresholds | 0.35, 0.55 | 0.2 – 0.6, 0.4 – 0.8 |
| ρ | AI check catch rate (AI reliability) | 0.4 | 0 – 0.8 |
| c_reassign, c_check | Overhead (minutes) | 5, 3 | 1 – 10 |
| α, β | Human knowledge gain / penalty (Eq. 14) | 0.05, 0.05 | 0.01 – 0.2 |
| γ, δ | AI knowledge gain / penalty (Eq. 15) | 0.05, 0.05 | 0.01 – 0.2 |
| k_cand | Candidate workers for reassignment | 3 | 1 – 6 |
| λ_mem | Alignment-memory rate (Algorithm 3 line 18) | = κ = 0.10 (tied, decided 18 Nov 2026; no new free parameter) | 0 – 1 |
| c_ext | Externalization (documentation) cost, minutes | 4 | 1 – 10 |
| λ_max | Maximum weight of a validated item in M_H and M_A | 0.5 | 0 – 1 |
| v_min | Uses before a candidate item can be validated | 3 | 1 – 10 |
| v_tol | Validation tolerance below the pattern baseline (Wilson lower bound, z = 1) | 0.10 | 0 – 0.15 |
| ε_ext | Share of the tacit penalty removed by a validated item (**scenario assumption**) | 0.3 | **0** – 1 (always reported including 0) |
| clf | RandomForest, 300 trees, leaf 5, balanced; retrain every 50 tasks on all past tasks (expanding window). A pilot run gave test AUC 0.800 vs 0.775 for a 300-task sliding window | — | Retrain period 25 – 200; window: expanding vs 300 |

**Sensitivity analysis (R4.9, R6.7)**
1. Morris elementary-effects screening over all parameters (r = 20 trajectories).
2. Sobol first-order and total indices for the top 4 parameters (Saltelli sampling, N = 1,024).

---

## 8. Experiments

### 8.1 Conditions (baselines are re-implemented in this same testbed; numbers from other papers are never compared)

| Code | Condition | Answers |
|---|---|---|
| B0 | **Human-only.** No AI; requested worker, no checks | R4.4 |
| B1 | **No-SMM HAIT.** AI predicts and recommends checks from M_A alone; human acts on M_H; no alignment | R6.7 |
| B2 | **Static SMM** (defined 18 Nov 2026). P with every kind of updating off: the shared model is built once from the training period and used (case retrieval, clarification, knowledge graph from training), but there is no repair, no alignment memory, no new cases or items, and the team model, K_h and trust are frozen | R6.7 |
| B3 | **Rule-based allocation.** Fixed experience × complexity table (Novice + Hard → reassign/check) | R6.7 |
| B4 | **After-Action-Review alignment** (paper refs [21], [22]). Alignment only once per day, offline | R4.4 |
| B5 | **Capability-aware allocation** (ref [25]). Reassign by estimated capability, no mental-model exchange | R4.4 |
| B6 | **Bayesian teammate model** (ref [32]). Beta-Bernoulli teammate model only, no human-side model | R4.4 |
| B7 | **Trust-based reliance** (Lee & See, 2004). Trust update only, no alignment | R4.4 |
| **P** | **Proposed dynamic SMM** (all submodels) | — |

### 8.2 Ablations of P (R4.5)
- −repair (τ = 0)
- −trust update (κ = 0)
- −case retrieval (no Use Case 2 store)
- −teammate update (Beta frozen)
- −K_h in m3
- −LLM (I0 keyword interpreter)
- −externalization (no knowledge items; the SMM-KG holds only task, team and situation triples)
- −LLM externalizer (template-based items instead of G3)
- −maintenance (no validation or deprecation: every candidate is used immediately)
- −KG structure (defined 18 Nov 2026): a flat store, as in the submitted paper's `SMM ← SMM ∪ …`. Items keep their content but are not indexed by task pattern; for each task the validated item whose source request is most similar to the current request (Eq. 28, ≥ θ) is loaded, which can be an item of another pattern

### 8.3 Experiment blocks

| Block | Description |
|---|---|
| E1 | Main comparison: P vs B0–B7, 50 seeds |
| E2 | Ablations |
| E3 | Regime map (C4), decided 18 Nov 2026: 9 datasets from the same generator, novice share {0.15, 0.40, 0.65} × tacit share {0.15, 0.40, 0.65} (only the composition changes), × ρ {0.4, 0.8}. P vs B1 (No SMM) and P vs B6 (the strongest baseline in development runs); 20 seeds per cell; P − B1 and P − B6 with 95% CI and Holm over the 18 cells of each comparison |
| E4 | Sensitivity (§7) |
| E5 | Held-out regimes H1–H3 |
| E6 | GenAI: I0/I1/I2 field accuracy, Use Case 2 accuracy, downstream effect; G2 faithfulness |
| E7 | Engineering cost and scaling, decided 18 Nov 2026: P on teams of 20, 50, 100 and 200 workers (same composition proportions); wall-clock time per task decision (including AI retraining), knowledge-graph size and item-lookup time; 3 seeds per size; LLM latency per request comes from E6 |
| E8 | Knowledge modelling (C1, RQ5): KG growth curve (P6); within-pattern mismatch and round reduction after validation; novice tacit-task success × ε_ext ∈ {0, 0.15, 0.3, 0.6, 1}; G3 vs template externalizer; maintenance on vs off under a mid-run process change (the true difficulty of 3 patterns is shifted, so outdated items must be deprecated) |

### 8.4 Statistics
- Mean ± 95% CI over 50 seeds.
- Paired comparisons (same seeds): Wilcoxon signed-rank, or paired t-test when normality holds, with Holm correction.
- Effect sizes: Cohen's d_z or Cliff's δ.
- A difference is called "an improvement" only if it is significant **and** |effect| ≥ small.

---

## 9. Verification and validation (Sargent, 2013)

### 9.1 Verification (is the code the model?)
Automated tests (`pytest`):

| # | Test |
|---|---|
| V1 | Proposition 3: τ = 0 reproduces B1 *exactly* under the same seed; η = 0 reproduces B2 |
| V2 | Proposition 2: measured d_r matches (1 − η_H − η_A)^r d_0 to 1e-9 |
| V3 | Proposition 1: the consensus invariant holds |
| V4 | α, T, K stay within [0, 1] |
| V5 | With fixed reliability, trust converges to r within ±0.03 |
| V6 | Determinism: same seed gives byte-identical logs |
| V7 | Task conservation: every test task is executed exactly once |
| V8 | The environment reproduces the dataset: replaying the logged allocation with the generator seed reproduces the CSV outcomes |
| V9 | Leakage guard: `clf` raises if a post-task column is passed |
| V10 | With externalization off, the SMM-KG holds no knowledge items, and the run is identical to the "−externalization" ablation under the same seed |
| V11 | With λ_max = 0 and ε_ext = 0, items are created but have zero effect: outcomes equal the "−externalization" run apart from c_ext time |
| V12 | Loading a validated item never increases d_0 when both agents load the same values: d_0' = (1 − λ_ι) d_0 on the loaded dimensions (algebraic check) |
| V13 | Every item has a source episode and every triple has provenance; no item exists before its source episode's timestamp |
| V14 | A G3 item whose JSON fields disagree with the episode record by more than ±0.05 is rejected |

### 9.2 Validation (is the model credible for its purpose?)
- **Face validity.** A domain expert (SCCH co-author) reviews the target-task definitions, parameter ranges and example traces.
- **Pattern-oriented validation.** P1–P5 (§1.3) must be reproduced in B0/P runs.
- **Extreme-condition tests.** Examples: all experts → reassignment ≈ 0; ρ = 0 → checks never help; c_comm → ∞ → P ≈ B1; all tasks Explicit → no eligible episodes, so no items are externalized.
- **Held-out regimes.** H1–H3 (§6.1).
- **Stated limits.** The effect sizes are assumptions, not factory estimates. Claims are limited to the computational feasibility and the regime behaviour of a formalised scenario model (R6.10).

---

## 10. Reproducibility package (R4.10, R6.1, R6.8)
`dataset/generator/` (generator, audit, data dictionary) · `sim/` (Mesa model, submodels, tests) · `configs/*.yaml` (every experiment) · `llm/` (prompts, schemas, cache, logs) · `results/` (raw per-seed CSVs) · `figures/` (scripts) · `environment.yml` with pinned versions (Mesa 2.3.2, scikit-learn, numpy, pandas) · README with one command per figure. Release on GitHub plus Zenodo DOI.

---

## 11. Equation reconciliation (R4.7, R6.9)

| Paper eq. | Status in revision | Implementation |
|---|---|---|
| 1, 2 | **Implemented** (merged into 14–15 form) | §5.7 |
| 3, 4 (f, g) | **Implemented, now concrete** | f = environment §5.1; g = `clf` + teammate model §5.3 |
| 5, 6 (φ, ψ feedback) | **Implemented** as the repair round | §5.4 |
| 7, 8 (linear P–A coupling) | **Removed** (replaced by the decision + reliance model) | §5.5 |
| 9, 11 | **Kept** as the cumulative form of 14–15 (identity, no new symbol) | — |
| 10 (β estimate) | **Replaced** by a parameter with a sensitivity range | §7 |
| 12, 13 (dK/dT, U(γ)) | **Removed** (conceptual, not used) | — |
| 14, 15 | **Implemented** | §5.7 |
| 16 (skill) | **Replaced** by training-period accuracy (Eq. 16 ranked experts lowest with this data) | §5.7 |
| 17–20 (train/predict) | **Implemented correctly** (real labels, temporal split, metrics) | §2.2, §6.1 |
| 21–23 (0.9×, +5) | **Removed** | — |
| 24 (errors = 100 − acc) | Kept as a reported metric | §6.3 |
| 25 (DQ Good/Bad/Mixed) | **Replaced** by decision correctness vs the counterfactual oracle | §6.3 |
| 26 (probability = rand) | **Removed**; replaced by calibrated `clf` probability | §5.3 |
| 27, 28, 29 (Use Case 2) | **Implemented**, with I1/I2 as alternatives; Eq. 29 cases become Case nodes of the SMM-KG | §5.2, §5.9 |
| Alg. 2 l.9, 20; Alg. 3 l.9, 18 (`SMM ← SMM ∪ …`) | **Replaced** by typed triple insertion into the SMM-KG | §5.9 |
| Use Case 1 (KnowledgeType "not used directly for computations") | **Now computational**: drives externalization eligibility, β(KT) in the environment, and m2 | §5.3, §5.9 |
| Alg. 3 (f_h, C, f_a, sim, τ, update_trust) | **All defined** | §5.3–5.6 |
| New | α_t = 1 − d_t; repair operator; Propositions 1–3; trust update; item loading (§5.9c) | §5.4, §5.6, §5.9 |

Result: about 10 numbered equations in the revised methods section (down from 29), each one implemented.

---

## 12. Reviewer-comment map (R4, R6)

| Comment | Addressed by |
|---|---|
| R4.1 organisation, R4.12 / R6.1 presentation | Paper rewrite around this spec; single clean PDF; CCS concepts, year, metadata fixed |
| R4.2 figures | Regenerate all figures from scripts (vector PDF, ≥ 8 pt fonts, CIs) |
| R4.3 target tasks | §1.2 |
| R4.4 benchmarks | §8.1 B3–B7 |
| R4.5 ablation | §8.2 |
| R4.6 novelty | §0 C1–C5; related-work positioning (Scheutz 2017; Narayanan 2025; AAR refs; DeGroot 1974; Nikolaidis 2015; DASH 2025; GenAI-SECI 2026; Teaming.AI KG work) |
| Title / R4.6 / R6.6: where is knowledge modelling | §5.9 SMM-KG schema, externalization, maintenance; E8; ablations "−externalization", "−KG structure" |
| R4.7 / R6.9 equations | §5.4 propositions, §11 |
| R4.8 synthetic data | Documented generator; held-out regimes §6.1; claims limited §9.2 |
| R4.9 statistics, sensitivity | §7, §8.4 |
| R4.10 reproducibility | §6, §7, §10 |
| R4.11 engineering value | E7, §6.3 |
| R6.2 generative AI | §5.8, E6 |
| R6.3 0.9 / +5 rules | §5.1 (removed) |
| R6.4 y_train = [1] | §2.2, §6.1 (real classifier and split) |
| R6.5 ODD | This document |
| R6.6 quantitative SMM | §5.3–5.6 |
| R6.7 baselines, seeds, sensitivity, effect sizes | §8 |
| R6.8 proxies, validation | §6.3 note; H1–H3; §9.2 |
| R6.10 moderate claims | §9.2 last bullet; conclusion rewrite |
| R6.11 references | Add Scheutz et al. 2017, Sargent 2013, Narayanan et al. 2025, Grimm et al. 2020; plus Aamodt & Plaza 1994 (CBR, UC2) |
