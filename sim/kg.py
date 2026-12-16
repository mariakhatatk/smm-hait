"""SMM knowledge graph, knowledge items and externalization (ODD §5.9; contribution C1).

The SMM is a typed multigraph of triples (subject, relation, object) with value, provenance, time and
confidence, organised into the four SMM components: task, team, situation and interaction. Knowledge
items are explicit knowledge externalized from alignment episodes on tacit/implicit tasks (SECI-inspired,
Nonaka & Takeuchi 1995). Items are candidates until their record validates them; validated items can be
deprecated when outcomes fall below the pattern's baseline.
"""
from math import sqrt

import networkx as nx

COMPONENT = {"requires": "task", "hasDifficulty": "task", "hasRisk": "task", "capableOf": "team",
             "hasExperience": "team", "hasKnowledge": "team", "currentStrain": "situation",
             "trusts": "interaction", "mismatchRate": "interaction", "derivedFrom": "interaction",
             "about": "items", "instanceOf": "cases"}


def pattern_of(attrs):
    return (attrs["TaskType"], attrs["TaskComplexity"], attrs["KnowledgeType"])


def wilson_interval(k, n, z=1.0):
    """Wilson score interval for a success rate k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def wilson_lower(k, n, z=1.0):
    return wilson_interval(k, n, z)[0]


def consistent(claim, k, n, z, tol):
    """K2: the item's claimed success rate is consistent with k successes in n later tasks."""
    lo, hi = wilson_interval(k, n, z)
    return lo - tol <= claim <= hi + tol


class SMMKnowledgeGraph:
    def __init__(self, cfg, maintenance=True):
        self.cfg = cfg["knowledge_graph"]
        self.maintenance = maintenance     # ablation "-maintenance": items count as validated at once, never deprecated
        self.g = nx.MultiDiGraph()
        self.items = {}            # pattern -> item dict
        self.baseline = {}         # pattern -> training-period success rate
        self.n_triples = 0

    # ----- triples -----
    def add(self, s, rel, o, value=None, prov="system", t=-1, conf=1.0):
        self.g.add_edge(s, o, key=rel, rel=rel, component=COMPONENT[rel], value=value, prov=prov, t=t, conf=conf)
        self.n_triples += 1

    def update(self, s, rel, o, value, prov, t, conf=1.0):
        """Replace the latest value of a relation between s and o (keeps the graph compact)."""
        if self.g.has_edge(s, o, key=rel):
            self.g.remove_edge(s, o, key=rel)
            self.n_triples -= 1
        self.add(s, rel, o, value, prov, t, conf)

    def init_from_history(self, hist, teammate):
        for pat, g in hist.groupby(["TaskType", "TaskComplexity", "KnowledgeType"]):
            node = "|".join(pat)
            self.baseline[pat] = float(g["success"].mean())
            self.add(node, "requires", pat[2], prov="data", t=-1)
            self.add(node, "hasRisk", "risk", value=1 - self.baseline[pat], prov="data", t=-1)
        for (w, tt), (a, b) in teammate.ab.items():
            self.add(w, "capableOf", tt, value=a / (a + b), prov="ai", t=-1, conf=(a + b))
        for w, g in hist.groupby("HumanID"):
            self.add(w, "hasExperience", g["ExperienceLevel"].iloc[0], prov="data", t=-1)

    # ----- knowledge items -----
    def validated_item(self, pat):
        it = self.items.get(pat)
        return it if it is not None and it["status"] == "validated" else None

    def most_similar_validated(self, vec, theta):
        """Flat-store retrieval for the '-KG structure' ablation (no pattern index)."""
        best, best_sim = None, theta
        for it in self.items.values():
            if it["status"] != "validated":
                continue
            for v in it.get("vecs", []):
                if v is not None and v.any() and vec.any():
                    sim = float(v @ vec)
                    if sim >= best_sim:
                        best, best_sim = it, sim
        return best

    def externalize(self, episode, t, writer):
        """Turn an eligible alignment episode into (or merge it into) the item of its pattern."""
        pat = episode["pattern"]
        fields = writer(episode)
        if not check_fields(fields, episode):          # test V14: reject unsupported fields
            return None
        it = self.items.get(pat)
        if it is None or it["status"] == "deprecated":
            it = {"pattern": pat, "fields": dict(fields), "n_episodes": 1,
                  "status": "candidate" if self.maintenance else "validated",
                  "knowledge_status": "explicit", "source_t": t, "created_t": t, "uses": 0, "successes": 0,
                  "recent": [], "writer": writer.__name__, "vecs": [episode.get("vec")]}
            self.items[pat] = it
            self.add("|".join(pat), "about", f"item:{'|'.join(pat)}", value=fields, prov=writer.__name__, t=t)
        else:
            n = it["n_episodes"]
            for k in ("expected_difficulty", "expected_knowledge_need", "expected_success"):
                it["fields"][k] = (it["fields"][k] * n + fields[k]) / (n + 1)
            it["fields"]["key_cue"], it["fields"]["action"] = fields["key_cue"], fields["action"]
            it["n_episodes"] = n + 1
            it.setdefault("vecs", []).append(episode.get("vec"))
        return it

    def record_outcome(self, pat, success):
        """K2 (design review, 18 Nov 2026): an item is validated when later experience is consistent with
        its claim (the pattern's expected success rate), and deprecated when recent experience is not.
        Outcomes are those of tasks of the pattern after the item was created."""
        it = self.items.get(pat)
        if it is None or it["status"] == "deprecated":
            return
        if not self.maintenance:
            it["uses"] += 1
            it["successes"] += int(success)
            return
        it["uses"] += 1
        it["successes"] += int(success)
        it["recent"] = (it["recent"] + [int(success)])[-self.cfg["deprecation_window"]:]
        claim, z, tol = it["fields"]["expected_success"], self.cfg["wilson_z"], self.cfg["v_tol"]
        if it["status"] == "candidate" and it["uses"] >= self.cfg["v_min"]:
            if consistent(claim, it["successes"], it["uses"], z, tol):
                it["status"] = "validated"
        elif it["status"] == "validated" and len(it["recent"]) == self.cfg["deprecation_window"]:
            if not consistent(claim, sum(it["recent"]), len(it["recent"]), z, tol):
                it["status"] = "deprecated"

    def confidence(self, it):
        """Only validated items are loaded; validation is the evidence for the item, so its weight is 1.
        (Before K2 this was the pattern's success rate, which no longer measures whether the item is true.)"""
        return 1.0 if it["status"] == "validated" else 0.0


# ----- externalizers (G3 will be the LLM version; this is the template baseline) -----
DIM_NAMES = ["difficulty", "knowledge_need", "capability", "strain", "expected_success"]


def template_writer(ep):
    """Template externalizer: fields copied from the episode record; no free text is invented."""
    gap = [abs(a - b) for a, b in zip(ep["m_h0"], ep["m_a0"])]
    key = DIM_NAMES[max(range(len(gap)), key=gap.__getitem__)]
    risk = 1 - ep["m_star"][4]
    action = "pair with expert" if (risk > 0.5 and ep["executor_experience"] == "Novice") else \
             ("check" if risk > 0.45 else "proceed")
    # K3: `action` documents the item (item text, RDF export); no decision in the model reads it.
    return {"pattern": ep["pattern"], "expected_difficulty": float(ep["m_star"][0]),
            "expected_knowledge_need": float(ep["m_star"][1]),
            "expected_success": float(ep["m_star"][4]), "key_cue": key, "action": action,
            "text": f"{' '.join(ep['pattern'])}: watch {key}; recommended: {action}."}


def check_fields(fields, ep, tol=0.05):
    """V14: an item is accepted only if its structured fields agree with the episode record."""
    try:
        return (tuple(fields["pattern"]) == tuple(ep["pattern"])
                and abs(fields["expected_difficulty"] - ep["m_star"][0]) <= tol
                and abs(fields["expected_knowledge_need"] - ep["m_star"][1]) <= tol
                and abs(fields["expected_success"] - ep["m_star"][4]) <= tol
                and fields["key_cue"] in DIM_NAMES
                and fields["action"] in {"proceed", "check", "pair with expert"})
    except (KeyError, TypeError):
        return False


def export_turtle(kg, path):
    """Export the graph to RDF/Turtle so that it can be inspected with standard tools."""
    from rdflib import Graph, Literal, Namespace, URIRef
    ns = Namespace("https://example.org/smm-hait#")
    out = Graph()
    for s, o, data in kg.g.edges(data=True):
        out.add((URIRef(ns[str(s).replace("|", "_").replace(" ", "_")]), ns[data["rel"]],
                 Literal(str(data["value"]) if data["value"] is not None else str(o))))
    out.serialize(destination=str(path), format="turtle")
