"""Mesa model: Algorithm 1 (simulation protocol) and Algorithm 2 (per-task teaming cycle).

Step 4 adds Use Case 2 (free-text requests, keyword interpreter, case retrieval, clarification) and the
SMM knowledge graph with externalization (ODD §5.2, §5.9). Still to come: remaining baselines B3-B7
(step 5), the LLM interpreter and externalizer (step 8), Use Case 3 departures.
"""
import mesa
import numpy as np
import pandas as pd

from sim import smm
from sim.ai_learning import RiskModel, TeammateModel
from sim.config import ROOT, load_config
from sim.data import PRE_TASK_FEATURES, load_tasks, temporal_split
from sim.environment import Environment
from sim.interpret import CaseBase, KeywordInterpreter, feature_vector
from sim.kg import SMMKnowledgeGraph, pattern_of, template_writer

# Decisions (reassignment, AI check) are recommended by the AI coordinator from its own model M_A
# (submitted Algorithm 3, line 21). In P that model has been aligned with the human (lines 14-17) and
# carries what earlier alignments taught it about this worker (line 18, `memory`).
# Flags: retrieval = Use Case 2 case retrieval; clarify = ask the human when a request matches no case;
# cases_grow = store new cases; kg = knowledge graph; decider = who sets the decision estimate
# ("ai": classifier-based M_A; "rule": fixed table; "static": static capability table; "bayes": Beta
# teammate model); aar = alignment only in an end-of-day review; externalize / maintenance /
# teammate_update = parts of P that ablations switch off.
BASE = dict(ai=True, repair=False, trust_update=False, smm_updates=True, memory=False, retrieval=False,
            clarify=False, cases_grow=False, kg=False, decider="ai", aar=False, externalize=True,
            maintenance=True, teammate_update=True, kg_flat=False)
CONDITIONS = {
    "P":         {**BASE, "repair": True, "trust_update": True, "memory": True, "retrieval": True,
                  "clarify": True, "cases_grow": True, "kg": True},
    "no_repair": {**BASE, "trust_update": True, "retrieval": True, "clarify": True, "cases_grow": True},
    "B0":        {**BASE, "ai": False, "smm_updates": False},                       # human only
    "B1":        dict(BASE),                                                      # no SMM
    # B2 static SMM (decided 18 Nov 2026): P with every kind of updating off. The shared model is built
    # once from the training period and used (cases, clarification, knowledge graph), never updated.
    "B2":        {**BASE, "retrieval": True, "clarify": True, "kg": True, "externalize": False,
                  "smm_updates": False},
    "B3":        {**BASE, "decider": "rule"},                                     # rule-based allocation
    "B4":        {**BASE, "trust_update": True, "memory": True, "aar": True},     # after-action review
    "B5":        {**BASE, "decider": "static"},                                   # capability-aware (static)
    "B6":        {**BASE, "decider": "bayes"},                                    # Bayesian teammate model
    "B7":        {**BASE, "trust_update": True},                                  # trust-based reliance
}
# Ablations of P (ODD §8.2): (condition, flag overrides, config overrides)
ABLATIONS = {
    "-repair":           ("P", {}, {"alignment": {"tau": 0.0}}),
    "-trust update":     ("P", {"trust_update": False}, {}),
    "-case retrieval":   ("P", {"retrieval": False, "clarify": False, "cases_grow": False}, {}),
    "-teammate update":  ("P", {"teammate_update": False}, {}),
    "-K_h in m3":        ("P", {}, {"mental_model": {"capability_blend_kh": 0.0}}),
    "-externalization":  ("P", {"externalize": False}, {}),
    "-maintenance":      ("P", {"maintenance": False}, {}),
    "-KG structure":     ("P", {"kg_flat": True}, {}),
}
TASK_FIELDS = ["TaskType", "TaskComplexity", "KnowledgeType", "ToolsUsed"]
STATE_TO_COLUMN = {"fatigue": "FatigueLevel", "motivation": "MotivationalLevel", "stress": "StressLevel",
                   "comm": "CommunicationFrequency", "collab": "CollaborationScore",
                   "feedback": "FeedbackResponseTime", "learning_curve": "LearningCurve",
                   "confidence": "ConfidenceLevel", "emotion": "EmotionalState", "trend": "PerformanceTrend"}


def _clip(x):
    return min(1.0, max(0.0, float(x)))


def lambda_mem(cfg):
    """Alignment-memory rate: tied to the trust learning rate kappa unless a number is given."""
    v = cfg["alignment"]["lambda_mem"]
    return cfg["trust"]["kappa"] if v == "tied_to_kappa" else float(v)


def skill_match(skill, task_type):
    return (skill == "Technical" and task_type == "Physical") or (skill == "Problem-Solving" and task_type == "Cognitive")


class HumanAgent(mesa.Agent):
    def __init__(self, unique_id, model, hid, experience, skill, bias, k_h0, t0, acc_mean):
        super().__init__(unique_id, model)
        self.hid, self.experience, self.skill = hid, experience, skill
        self.bias = bias            # self-report bias on strain (m4)
        self.k_h = k_h0             # knowledge level, paper Eq. 14
        self.trust = t0             # trust in the AI
        self.acc_mean, self.n_acc = acc_mean, 1
        self.memory = 0.0           # alignment memory: shift of the own expected success learned in repairs


class AIAgent(mesa.Agent):
    def __init__(self, unique_id, model, cfg, seed, hist):
        super().__init__(unique_id, model)
        self.risk = RiskModel(cfg, seed).fit(hist)
        self.teammate = TeammateModel(cfg).init_from(hist)
        self.k_a = cfg["knowledge_update"]["k_a0"]
        self.a_bar, self.n_a = None, 0
        self.kh_view = {}           # the AI's copy of each worker's K_h (frozen in the static-SMM baseline)
        self.memory = {}            # alignment memory per worker (Algorithm 3, line 18)


def initial_knowledge(hist, cfg):
    """K_h(0) = the worker's mean accuracy in the training period / 100, the same units in which Eq. 14
    updates K_h (decided 18 Nov 2026). Replaces the paper's Eq. 16 (S_l = E^zeta * L^eta): in the data,
    LearningCurve is learning *speed*, highest for novices, so Eq. 16 gave experts the lowest knowledge."""
    return (hist.groupby("HumanID")["HumanAccuracy"].mean() / 100).to_dict()


def data_paths(data_dir=None):
    """Files of a dataset folder: the released data (default) or a generated E3/E7 variant."""
    from pathlib import Path
    if data_dir is None:
        d = ROOT / "data"
        return {"tasks": d / "smm_task_performance_v2.csv", "requests": d / "task_requests.csv",
                "traits": d / "generation_params.json", "llm": ROOT / "llm" / "outputs"}
    d = Path(data_dir)
    return {"tasks": d / "smm_task_performance.csv", "requests": d / "task_requests.csv",
            "traits": d / "generation_params.json", "llm": d / "llm"}


def load_interpretations(kind, hist, test, llm_dir=None):
    """How the AI reads each test request (ODD §5.2).
    "keyword" = I0 (paper Eq. 27); "oracle" = true attributes; "file:<name>" = precomputed G1 (LLM) or
    I1 (embedding) output in llm/outputs/g1_<name>.csv. A field the file marks as invalid (missing) falls
    back to the keyword reading of that field."""
    keyword = KeywordInterpreter(hist)
    kw = [keyword.interpret(t) for t in test["request"]]
    if kind == "keyword":
        return kw
    if kind == "oracle":
        return [{f: r[f] for f in TASK_FIELDS} for r in test.to_dict("records")]
    if kind.startswith("file:"):
        name = kind[5:].replace(":", "_").replace("/", "_")
        g1 = pd.read_csv((llm_dir or ROOT / "llm" / "outputs") / f"g1_{name}.csv").set_index("Task")
        out = []
        for task, k in zip(test["Task"], kw):
            r = g1.loc[task]
            out.append({f: (r[f] if isinstance(r[f], str) and r[f] else k[f]) for f in TASK_FIELDS})
        return out
    raise ValueError(f"unknown interpreter: {kind}")


def load_with_requests(df=None, paths=None):
    paths = paths or data_paths()
    df = load_tasks(paths["tasks"]) if df is None else df
    req = pd.read_csv(paths["requests"])[["Task", "request"]]
    return df.merge(req, on="Task", how="left", validate="one_to_one")


class SMMHAITModel(mesa.Model):
    def __init__(self, condition="P", seed=0, cfg=None, df=None, flags=None, data_dir=None):
        super().__init__()
        self.cfg = cfg or load_config()
        self.cond = {**CONDITIONS[condition], **(flags or {})}
        if not self.cfg["knowledge_graph"]["enabled"]:
            self.cond["kg"] = False
        self.condition, self.seed = condition, seed
        env_ss, dec_ss, bias_ss, ai_ss, uc3_ss = np.random.SeedSequence(seed).spawn(5)   # first four unchanged
        self.rng = np.random.default_rng(dec_ss)          # decisions and reliance
        self.ai_rng = np.random.default_rng(ai_ss)        # AI sensor noise
        self.paths = data_paths(data_dir)
        df = load_with_requests(df, self.paths)
        self.hist, self.test = temporal_split(df, self.cfg["run"]["split_date"])
        self.env = Environment(self.hist, seed=env_ss, traits_path=self.paths["traits"])

        bias_rng = np.random.default_rng(bias_ss)
        mm, k0 = self.cfg["mental_model"], initial_knowledge(self.hist, self.cfg)
        profile = df.groupby("HumanID")[["ExperienceLevel", "SkillLevel"]].first()
        self.humans = {}
        for i, hid in enumerate(sorted(profile.index)):
            h = self.hist[self.hist["HumanID"] == hid]
            self.humans[hid] = HumanAgent(i, self, hid, profile.loc[hid, "ExperienceLevel"],
                                          profile.loc[hid, "SkillLevel"],
                                          bias_rng.normal(mm["human_bias_mean"], mm["human_bias_sd"]),
                                          k0[hid], self.cfg["trust"]["t0"], h["HumanAccuracy"].mean() / 100)
        # What the AI may learn from (ODD §6.1). Normally the whole training period; in the held-out regimes
        # H1 (unseen workers) and H2 (unseen difficulty) part of it is withheld. The environment always
        # uses the full history: only the AI's knowledge is restricted.
        ho = self.cfg["heldout"]
        self.heldout_workers = set()
        self.ai_hist = self.hist
        if ho["mode"] == "unseen_workers":
            ids = sorted(self.humans)
            self.heldout_workers = set(ids[4 * ho["fold"]: 4 * ho["fold"] + 4])
            self.ai_hist = self.hist[~self.hist["HumanID"].isin(self.heldout_workers)].reset_index(drop=True)
        elif ho["mode"] == "unseen_difficulty":
            self.ai_hist = self.hist[self.hist["TaskComplexity"] != "Hard"].reset_index(drop=True)
        self.ai = AIAgent(len(self.humans), self, self.cfg, seed, self.ai_hist) if self.cond["ai"] else None
        if self.ai:
            self.ai.kh_view = {hid: hu.k_h for hid, hu in self.humans.items()}
            if self.heldout_workers:                      # the AI knows nothing about unseen workers
                known = [v for h, v in self.ai.kh_view.items() if h not in self.heldout_workers]
                for h in self.heldout_workers:
                    self.ai.kh_view[h] = float(np.mean(known))
            # Use Case 2: the AI reads each request; interpretations are deterministic and precomputed.
            self.interp = load_interpretations(self.cfg["use_case_2"]["interpreter"], self.ai_hist, self.test,
                                               self.paths["llm"])
            self.cases = CaseBase()
            if self.cond["retrieval"]:
                for text, s in zip(self.ai_hist["request"], self.ai_hist["success"]):
                    self.cases.add(feature_vector(text), s)
        if self.cond["decider"] == "static":              # B5: success rate by experience x complexity x skill match
            h = self.ai_hist.assign(match=[skill_match(s_, t_) for s_, t_ in zip(self.ai_hist["SkillLevel"], self.ai_hist["TaskType"])])
            self.static_table = h.groupby(["ExperienceLevel", "TaskComplexity", "match"])["success"].mean().to_dict()
            self.static_prior = float(self.ai_hist["success"].mean())
        self._pending = []                                 # B4: mismatch episodes waiting for the daily review
        # Use Case 3 (ODD §1.4): two experts leave on the departure date; selection fixed before the run.
        uc3 = self.cfg["use_case_3"]
        self.leavers, self.departed, self.departure_t = [], set(), None
        if uc3["active"]:
            experts = sorted(h for h, hu in self.humans.items() if hu.experience == "Expert")
            n = uc3["n_departing_experts"]
            if uc3["selection"] == "most_tacit_episodes":     # Tacit tasks done in the training period
                counts = self.hist[self.hist["KnowledgeType"] == "Tacit"].groupby("HumanID").size()
                self.leavers = sorted(experts, key=lambda h: (-int(counts.get(h, 0)), h))[:n]
            else:
                self.leavers = [str(h) for h in np.random.default_rng(uc3_ss).choice(experts, size=n, replace=False)]
            self.departure = pd.Timestamp(uc3["departure_date"])
        self.kg = None
        if self.cond["kg"]:
            self.kg = SMMKnowledgeGraph(self.cfg, maintenance=self.cond["maintenance"])
            self.kg.init_from_history(self.ai_hist, self.ai.teammate)
        self.completed = []        # executed tasks (features + simulated outcome) for AI retraining
        self.t = 0
        self.log = []
        self._block_pred = None

    # ---------- helpers ----------
    def _row_for(self, row, hid, state):
        """Pre-task feature row of worker hid doing this task (used for counterfactual candidates)."""
        r = dict(row)
        r["HumanID"] = hid
        r["ExperienceLevel"] = self.humans[hid].experience
        r["SkillLevel"] = self.humans[hid].skill
        for k, col in STATE_TO_COLUMN.items():
            r[col] = state[k]
        return r

    @staticmethod
    def _as_read(row, attrs):
        """The task row as the AI reads it: task fields replaced by its interpretation."""
        r = dict(row)
        r.update(attrs)
        return r

    def _predict(self, rows):
        return self.ai.risk.predict(pd.DataFrame(rows))

    def _ai_estimate(self, hid, p_a):
        """The AI's expected success for a worker: classifier output plus what earlier alignments
        taught it about that worker (alignment memory, Algorithm 3 line 18; zero unless memory is on)."""
        return _clip(p_a + self.ai.memory.get(hid, 0.0))

    def _find_item(self, pattern, vec):
        """Item retrieval. Structured KG: by task pattern. Ablation '-KG structure' (flat store, like the
        submitted paper's SMM <- SMM U ...): no pattern index; the validated item whose source request
        is most similar to this request (paper Eq. 28) is used if the similarity reaches theta."""
        if not self.cond["kg_flat"]:
            return self.kg.validated_item(pattern)
        return self.kg.most_similar_validated(vec, self.cfg["use_case_2"]["theta"])

    def _load_item(self, m, item):
        """ODD §5.9c after K1 (design review, 18 Nov 2026): a validated item is task knowledge, so it is
        blended into the task-model dimensions only: m1 (difficulty) and m2 (knowledge-transfer need).
        It does not touch m5 (expected success), which belongs to the team model of each worker."""
        lam = self.kg.confidence(item) * self.cfg["knowledge_graph"]["lambda_max"]
        m = m.copy()
        m[0] = (1 - lam) * m[0] + lam * item["fields"]["expected_difficulty"]
        m[1] = (1 - lam) * m[1] + lam * item["fields"]["expected_knowledge_need"]
        return m

    # ---------- Algorithm 1: main loop ----------
    def run(self):
        while self.t < len(self.test):
            self.step()
        return pd.DataFrame(self.log)

    def step(self):
        cfg, every = self.cfg, self.cfg["ai_learning"]["retrain_every"]
        if self.ai and self.t % every == 0:
            if self.t > 0:                                         # Algorithm 1 line 14: expanding window
                train = pd.concat([self.ai_hist, pd.DataFrame(self.completed)], ignore_index=True)
                self.ai.risk = RiskModel(cfg, self.seed).fit(train)
            block = self.test.iloc[self.t:self.t + every].to_dict("records")
            self._block_pred = self._predict([self._as_read(r, self.interp[self.t + i]) for i, r in enumerate(block)])
        row = self.test.iloc[self.t].to_dict()
        p_a = self._block_pred[self.t % every] if self.ai else None
        if self.leavers and not self.departed and row["start"] >= self.departure:
            self.departed, self.departure_t = set(self.leavers), self.t
        forced = False
        if row["HumanID"] in self.departed:                 # UC3: the requested worker has left
            sub, state = self._substitute(row)
            row = self._row_for(row, sub, state if state is not None else self.env.counterfactual_state(sub, row))
            forced = True
            if self.ai:
                p_a = float(self._predict([self._as_read(row, self.interp[self.t])])[0])
        self.cycle(row, p_a, forced)
        if self.cond["aar"]:
            nxt = self.t + 1
            if nxt >= len(self.test) or self.test.iloc[nxt]["start"].date() != row["start"].date():
                self._aar_session()
        self.t += 1

    def available(self, exclude=None):
        return [h for h in self.humans if h not in self.departed and h != exclude]

    def _substitute(self, row):
        """UC3: reallocate a task requested from a departed worker, using each condition's own decision
        basis (ODD §1.4, §5.5). Returns (worker, pre-task state or None)."""
        k = self.cfg["decision"]["k_cand"]
        pool = self.available()
        cands = [str(c) for c in self.rng.choice(pool, size=min(max(k, 1), len(pool)), replace=False)]
        if not self.ai:
            return cands[0], None
        interp = self.interp[self.t]
        if self.cond["decider"] == "rule":
            experts = [c for c in cands if self.humans[c].experience == "Expert"]
            return (experts[0] if experts else cands[0]), None
        if self.cond["decider"] in ("static", "bayes"):
            est = {c: self._baseline_estimate(c, interp) for c in cands}
            return max(est, key=est.get), None
        states = {c: self.env.counterfactual_state(c, row) for c in cands}
        rows = {c: self._row_for(row, c, states[c]) for c in cands}
        pa = dict(zip(cands, self._predict([self._as_read(rows[c], interp) for c in cands])))
        est = {c: self._ai_estimate(c, smm.team_task_estimate(pa[c], self.ai.teammate.mean(c, interp["TaskType"]),
                                                               self.ai.kh_view[c], self.cfg)) for c in cands}
        best = max(est, key=est.get)
        return best, states[best]

    def _aar_session(self):
        """B4: after-action review at the end of a working day (refs [21], [22]): the day's mismatch
        episodes are aligned offline; what is learned enters the alignment memory for later tasks.
        The review time is charged to the day's last task."""
        if not self._pending:
            return
        cfg, lam = self.cfg, lambda_mem(self.cfg)
        total = 0
        for ep in self._pending:
            _, r, _, _, h_al, a_al = smm.align(ep["m_h"], ep["m_a"], cfg)
            total += r
            hu = self.humans[ep["req"]]
            hu.memory = (1 - lam) * hu.memory + lam * (h_al[4] - ep["m_h_ref"][4])
            self.ai.memory[ep["req"]] = (1 - lam) * self.ai.memory.get(ep["req"], 0.0) + lam * (a_al[4] - ep["m_a_ref"][4])
        cost = total * cfg["alignment"]["c_comm"]
        self.log[-1]["overhead"] += cost
        self.log[-1]["time"] += cost
        self.log[-1]["aar_rounds"] = total
        self._pending = []

    def _baseline_estimate(self, hid, interp):
        """Decision estimate of baselines B5 (static capability table) and B6 (Bayesian teammate model)."""
        if self.cond["decider"] == "bayes":
            return self.ai.teammate.mean(hid, interp["TaskType"])
        hu = self.humans[hid]
        key = (hu.experience, interp["TaskComplexity"], skill_match(hu.skill, interp["TaskType"]))
        return self.static_table.get(key, self.static_prior)

    def _baseline_decide(self, row, interp):
        """Baselines B3, B5, B6: no mental models and no alignment; the task is known only as read."""
        cfg_dec = self.cfg["decision"]
        req = row["HumanID"]
        executor, state, row_exec = req, self.env.observed_state(row), row
        reassigned, overhead, p_star, p_exec = False, 0.0, np.nan, np.nan
        others = self.available(exclude=req)
        if self.cond["decider"] == "rule":                  # B3: fixed experience x complexity table
            exp, cx = self.humans[req].experience, interp["TaskComplexity"]
            check = (exp == "Novice" and cx in ("Hard", "Medium")) or (exp == "Intermediate" and cx == "Hard")
            if exp == "Novice" and cx == "Hard" and cfg_dec["k_cand"] > 0:
                cands = self.rng.choice(others, size=min(cfg_dec["k_cand"], len(others)), replace=False)
                experts = [c for c in cands if self.humans[c].experience == "Expert"]
                if experts:
                    executor = experts[0]
                    state = self.env.counterfactual_state(executor, row)
                    row_exec, reassigned = self._row_for(row, executor, state), True
                    overhead += cfg_dec["c_reassign"]
            return executor, state, row_exec, p_star, p_exec, reassigned, check, overhead
        p_star = p_exec = self._baseline_estimate(req, interp)
        if p_star < cfg_dec["p_min"] and cfg_dec["k_cand"] > 0:
            cands = self.rng.choice(others, size=min(cfg_dec["k_cand"], len(others)), replace=False)
            c_hat = {c: self._baseline_estimate(c, interp) for c in cands}
            best = max(c_hat, key=c_hat.get)
            if c_hat[best] - p_star >= cfg_dec["delta_min"]:
                executor = best
                state = self.env.counterfactual_state(best, row)
                row_exec, p_exec, reassigned = self._row_for(row, best, state), c_hat[best], True
                overhead += cfg_dec["c_reassign"]
        return executor, state, row_exec, p_star, p_exec, reassigned, p_star < cfg_dec["p_check"], overhead

    # ---------- Algorithm 2: one teaming cycle ----------
    def cycle(self, row, p_a, forced=False):
        cfg = self.cfg
        cfg_dec, cfg_uc2, cfg_kg = cfg["decision"], cfg["use_case_2"], cfg["knowledge_graph"]
        req = row["HumanID"]
        human = self.humans[req]
        truth = {f: row[f] for f in TASK_FIELDS}
        true_pat = pattern_of(truth)
        overhead, rounds, d0, d_fin = 0.0, 0, np.nan, np.nan
        if forced:                                         # UC3 reallocation of a departed worker's task
            overhead += cfg_dec["c_reassign"]
        executor, state, row_exec = req, self.env.observed_state(row), row
        check = relied = caught = reassigned = False
        known = clarified = externalized = reevaluated = False
        interp_ok = np.nan
        item_pattern = None
        p_h = p_star = p_a_exec = sim = np.nan

        if self.ai and self.cond["decider"] != "ai":
            interp = dict(self.interp[self.t])
            interp_ok = pattern_of(interp) == true_pat
            executor, state, row_exec, p_star, p_a_exec, reassigned, check, extra = self._baseline_decide(row, interp)
            overhead += extra
            relied = bool(check and self.rng.random() < self.humans[executor].trust)
        elif self.ai:
            # S2 interpret (Use Case 2, paper Eq. 27-28)
            interp = dict(self.interp[self.t])
            interp_ok = pattern_of(interp) == true_pat
            r_case = np.nan
            if self.cond["retrieval"]:
                sim, r_case = self.cases.retrieve(feature_vector(row["request"]), cfg_uc2["k_nearest"])
                known = sim >= cfg_uc2["theta"]
                if not known and self.cond["clarify"]:            # ask the human: true attributes revealed
                    interp, clarified = dict(truth), True
                    overhead += cfg_uc2["c_clar"]
                    p_a = float(self._predict([row])[0])
            p_used = (p_a + r_case) / 2 if (known and not np.isnan(r_case)) else p_a
            req_vec = feature_vector(row["request"])
            item = self._find_item(pattern_of(interp), req_vec) if self.kg else None
            item_pattern = item["pattern"] if item else None

            # S3 model: f_h (true task), f_a (task as read); then shared item, then alignment memory
            tm_mean = self.ai.teammate.mean(req, interp["TaskType"])      # task type as the AI reads it
            m_h_ref = smm.human_model(row, human.bias, cfg)
            m_a_ref = smm.ai_model(interp, p_used, tm_mean, self.ai.kh_view[req], row, self.ai_rng, cfg)
            if item:
                m_h_ref, m_a_ref = self._load_item(m_h_ref, item), self._load_item(m_a_ref, item)
            m_h, m_a = m_h_ref.copy(), m_a_ref.copy()
            if self.cond["memory"]:                                   # Algorithm 3, line 18 (persistence)
                m_h[4] = _clip(m_h[4] + human.memory)
                m_a[4] = self._ai_estimate(req, m_a[4])
            p_h = m_h[4]
            w = smm.weights(cfg)
            d0 = smm.distance(m_h, m_a, w)
            m_h0, m_a0 = m_h.copy(), m_a.copy()
            # S4 align (Algorithm 3, part A)
            mismatch = (1 - d0) < cfg["alignment"]["tau"]
            can_repair = self.cond["repair"] and (cfg["alignment"]["eta_h"] + cfg["alignment"]["eta_a"]) > 0
            if can_repair and mismatch:
                # Algorithm 3, line 16: the AI rebuilds its model with the human's understanding of the task.
                if interp != truth:
                    interp, reevaluated = dict(truth), True
                    overhead += cfg["alignment"]["c_comm"]           # the human explains the task: one exchange
                    p_a = float(self._predict([row])[0])
                    p_used = p_a
                    tm_mean = self.ai.teammate.mean(req, truth["TaskType"])
                    m_a_ref = smm.ai_model(truth, p_used, tm_mean, self.ai.kh_view[req], row, self.ai_rng, cfg)
                    item_ai = self._find_item(true_pat, req_vec) if self.kg else None
                    if item_ai:
                        m_a_ref = self._load_item(m_a_ref, item_ai)
                    m_a = m_a_ref.copy()
                    if self.cond["memory"]:
                        m_a[4] = self._ai_estimate(req, m_a[4])
                _, rounds, _, d_fin, m_h_al, m_a_al = smm.align(m_h, m_a, cfg)
            else:
                m_h_al, m_a_al, d_fin = m_h, m_a, d0
            overhead += rounds * cfg["alignment"]["c_comm"]
            if self.cond["aar"] and mismatch:                         # B4: keep the episode for the daily review
                self._pending.append({"req": req, "m_h": m_h, "m_a": m_a, "m_h_ref": m_h_ref, "m_a_ref": m_a_ref})
            if self.cond["memory"] and not self.cond["aar"]:          # store what this alignment taught
                lam = lambda_mem(cfg)
                human.memory = (1 - lam) * human.memory + lam * (m_h_al[4] - m_h_ref[4])
                self.ai.memory[req] = (1 - lam) * self.ai.memory.get(req, 0.0) + lam * (m_a_al[4] - m_a_ref[4])
            # S5 decide: the AI coordinator recommends from its (aligned) model (Algorithm 3, line 21)
            p_star = m_a_al[4]
            p_a_exec = p_star
            if p_star < cfg_dec["p_min"] and cfg_dec["k_cand"] > 0:
                others = self.available(exclude=req)
                cands = self.rng.choice(others, size=min(cfg_dec["k_cand"], len(others)), replace=False)
                c_states = {c: self.env.counterfactual_state(c, row) for c in cands}
                c_rows = {c: self._row_for(row, c, c_states[c]) for c in cands}
                c_pa = dict(zip(cands, self._predict([self._as_read(c_rows[c], interp) for c in cands])))
                c_hat = {c: self._ai_estimate(c, smm.team_task_estimate(
                    c_pa[c], self.ai.teammate.mean(c, interp["TaskType"]), self.ai.kh_view[c], cfg)) for c in cands}
                best = max(c_hat, key=c_hat.get)
                if c_hat[best] - p_star >= cfg_dec["delta_min"]:
                    executor, state, row_exec = best, c_states[best], c_rows[best]
                    p_a_exec, reassigned = c_hat[best], True
                    overhead += cfg_dec["c_reassign"]
            check = p_star < cfg_dec["p_check"]
            relied = bool(check and self.rng.random() < self.humans[executor].trust)

        # S6 execute (environment; the AI never executes a task)
        factor = 1.0
        if item_pattern == true_pat and truth["KnowledgeType"] == "Tacit":
            factor = 1 - cfg_kg["epsilon_ext"]                        # scenario assumption (ODD §5.9c)
        res = self.env.execute(executor, state, row_exec, tacit_penalty_factor=factor)
        success = res["success"]
        rho = cfg_dec["rho"]
        if cfg["heldout"]["mode"] == "reliability_shift":          # H3
            rho = cfg["heldout"]["rho_before"] if self.t < len(self.test) // 2 else cfg["heldout"]["rho_after"]
        if relied and not success and self.rng.random() < rho:
            success, caught = True, True
        if relied and res["success"]:
            overhead += cfg_dec["c_check"]

        # S7 update
        ex = self.humans[executor]
        ku = cfg["knowledge_update"]
        ex.k_h = _clip(ex.k_h + ku["alpha"] * (res["accuracy"] / 100 - ex.acc_mean)
                       - ku["beta"] * (not res["success"]))                               # Eq. 14
        ex.n_acc += 1
        ex.acc_mean += (res["accuracy"] / 100 - ex.acc_mean) / ex.n_acc
        if self.ai:
            has_estimate = not np.isnan(p_a_exec)                   # B3 (rules) has no probability estimate
            correct = has_estimate and ((p_a_exec >= 0.5) == res["success"])
            if self.cond["trust_update"] and has_estimate:
                ex.trust = smm.update_trust(ex.trust, correct, cfg)                       # Algorithm 3, part B
            if self.cond["smm_updates"]:
                if self.cond["teammate_update"]:
                    self.ai.teammate.update(executor, row["TaskType"], res["success"])
                self.ai.kh_view[executor] = ex.k_h
            if has_estimate:
                a = 1 - (p_a_exec - res["success"]) ** 2                                 # 1 - Brier
                self.ai.n_a += 1
                self.ai.a_bar = a if self.ai.a_bar is None else self.ai.a_bar + (a - self.ai.a_bar) / self.ai.n_a
                self.ai.k_a = _clip(self.ai.k_a + ku["gamma"] * (a - self.ai.a_bar) - ku["delta"] * (not correct))  # Eq. 15
            done = {c: row_exec[c] for c in PRE_TASK_FEATURES}
            done["success"] = int(res["success"])
            self.completed.append(done)
            if self.cond["cases_grow"]:
                self.cases.add(feature_vector(row["request"]), res["success"])           # paper Eq. 29
        if self.kg and self.cond["smm_updates"]:                     # a static SMM (B2) is never updated
            tt = row["TaskType"]
            self.kg.update(executor, "capableOf", tt, self.ai.teammate.mean(executor, tt), "ai", self.t)
            self.kg.update(executor, "currentStrain", "strain",
                           smm.strain(state["fatigue"], state["stress"]), "human", self.t)
            self.kg.update(executor, "trusts", "AI", ex.trust, "human", self.t)
            self.kg.record_outcome(true_pat, res["success"])          # outcomes after an item exists
            # Externalization (ODD §5.9b): a repaired mismatch on a tacit/implicit task
            if (self.cond["externalize"] and rounds > 0 and truth["KnowledgeType"] in ("Tacit", "Implicit")
                    and (ex.experience != "Novice" or res["success"])):
                episode = {"pattern": true_pat, "vec": feature_vector(row["request"]),
                           "m_h0": m_h0, "m_a0": m_a0, "m_star": (m_h_al + m_a_al) / 2,
                           "executor_experience": ex.experience}
                if self.kg.externalize(episode, self.t, template_writer) is not None:
                    externalized = True
                    overhead += cfg_kg["c_ext"]

        items = self.kg.items.values() if self.kg else []
        self.log.append({
            "condition": self.condition, "seed": self.seed, "t": self.t, "task": row["Task"],
            "start": row["start"], "requested": req, "executor": executor, "reassigned": reassigned,
            "experience_exec": ex.experience, "knowledge_type": row["KnowledgeType"],
            "complexity": row["TaskComplexity"], "check": check, "relied": relied, "caught": caught,
            "success": bool(success), "raw_success": bool(res["success"]), "accuracy": res["accuracy"],
            "time": res["ct"] + overhead, "overhead": overhead, "rounds": rounds,
            "alpha0": 1 - d0 if not np.isnan(d0) else np.nan,
            "alpha_final": 1 - d_fin if not np.isnan(d_fin) else np.nan,
            "p_h": p_h, "p_a": p_a, "p_star": p_star, "trust_exec": ex.trust, "k_h_exec": ex.k_h,
            "k_a": self.ai.k_a if self.ai else np.nan,
            "memory_h": human.memory if self.ai else np.nan,
            "memory_a": self.ai.memory.get(req, 0.0) if self.ai else np.nan,
            "interp_ok": interp_ok, "similarity": sim, "known": known, "clarified": clarified, "reevaluated": reevaluated,
            "item_used": item_pattern is not None, "item_matches_task": item_pattern == true_pat,
            "tacit_factor": factor, "externalized": externalized, "aar_rounds": 0, "forced_reassign": forced, "heldout_worker": req in self.heldout_workers, "after_departure": bool(self.departed),
            "n_items": sum(1 for _ in items) if self.kg else 0,
            "n_validated": sum(1 for i in items if i["status"] == "validated") if self.kg else 0,
        })
