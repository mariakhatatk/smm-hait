"""The three LLM roles of ODD §5.8, with frozen prompts and JSON schemas.

G1  task interpreter:     free-text request -> task fields + per-field confidence
G2  mismatch explainer:   gap between M_H and M_A -> cited dimensions + short explanation (evaluated only)
G3  knowledge externalizer: alignment-episode record -> knowledge-item fields + short operator text

Prompts are versioned. Any change to a prompt must change PROMPT_VERSION, which also changes the cache key.
The category definitions in G1 describe the categories in general terms; they do not list the request
vocabulary (unlike the keyword baseline I0, whose keywords were written from that vocabulary).
"""
import numpy as np

PROMPT_VERSION = "g-v1-2026-11-18"
FIELDS = {
    "TaskType": ["Cognitive", "Physical", "Mixed"],
    "TaskComplexity": ["Easy", "Medium", "Hard"],
    "KnowledgeType": ["Explicit", "Implicit", "Tacit"],
    "ToolsUsed": ["Software", "Tools", "None"],
}
DIM_NAMES = ["difficulty", "knowledge_need", "capability", "strain", "expected_success"]
ACTIONS = ["proceed", "check", "pair with expert"]

# ---------------- G1: task interpreter ----------------
G1_SYSTEM = """You read short work requests written by planners or operators in a manufacturing cell and
classify the task. Use these definitions:
- TaskType: Cognitive = inspection, quality control, measuring, checking parameters or defects;
  Physical = assembling, fitting, mounting parts; Mixed = machine setup, changeover, retooling.
- TaskComplexity: Easy = simple or routine; Medium = ordinary, moderately demanding; Hard = complex,
  difficult or non-standard.
- KnowledgeType: Explicit = done by a written procedure, manual or specification; Implicit = done the
  usual way, from routine experience; Tacit = needs feel, touch or expert judgement that is hard to put
  into words.
- ToolsUsed: Software = a computer system or software is used; Tools = hand or power tools are used;
  None = neither is mentioned.
If the request does not say something, give your best guess and a low confidence. Answer only with JSON."""

G1_SCHEMA = {
    "type": "object",
    "properties": {f: {"type": "object", "properties": {"value": {"type": "string", "enum": opts},
                                                        "confidence": {"type": "number"}},
                       "required": ["value", "confidence"]} for f, opts in FIELDS.items()},
    "required": list(FIELDS),
}


def g1_interpret(client, request):
    """Returns (fields dict, confidences dict, valid flag, from_cache)."""
    parsed, cached = client.chat_json(G1_SYSTEM, f"Request: {request}", G1_SCHEMA, PROMPT_VERSION)
    fields, conf, valid = {}, {}, True
    for f, opts in FIELDS.items():
        try:
            v = parsed[f]["value"]
            c = float(parsed[f]["confidence"])
            if v not in opts:
                raise ValueError
            fields[f], conf[f] = v, min(1.0, max(0.0, c))
        except (KeyError, TypeError, ValueError):
            fields[f], conf[f], valid = None, 0.0, False
    return fields, conf, valid, cached


# ---------------- G2: mismatch explainer (evaluated for faithfulness only) ----------------
G2_SYSTEM = """You help a human operator and an AI coordinator understand why their expectations about
a task differ. You receive both expectation vectors on five named dimensions (0 to 1). Name the two
dimensions with the largest disagreement and explain the disagreement in at most 40 words, using only
the numbers given. Answer only with JSON."""

G2_SCHEMA = {
    "type": "object",
    "properties": {"dimensions": {"type": "array", "items": {"type": "string", "enum": DIM_NAMES},
                                  "minItems": 2, "maxItems": 2},
                   "explanation": {"type": "string"}},
    "required": ["dimensions", "explanation"],
}


def g2_prompt(task, m_h, m_a):
    rows = "\n".join(f"- {d}: human {h:.2f}, AI {a:.2f}" for d, h, a in zip(DIM_NAMES, m_h, m_a))
    return f"Task: {task}\nExpectations:\n{rows}"


def g2_faithfulness(parsed, m_h, m_a, w):
    """Share of the cited dimensions that are among the true top-2 weighted gaps (0, 0.5 or 1)."""
    gaps = np.asarray(w) * np.abs(np.asarray(m_h) - np.asarray(m_a))
    top2 = {DIM_NAMES[i] for i in np.argsort(-gaps, kind="stable")[:2]}
    try:
        cited = set(parsed["dimensions"])
    except (KeyError, TypeError):
        return 0.0
    return len(cited & top2) / 2


def g2_explain(client, task, m_h, m_a):
    parsed, cached = client.chat_json(G2_SYSTEM, g2_prompt(task, m_h, m_a), G2_SCHEMA, PROMPT_VERSION)
    return parsed, cached


# ---------------- G3: knowledge externalizer ----------------
G3_SYSTEM = """You turn a resolved disagreement between a human operator and an AI coordinator into a
short, reusable knowledge item for other operators. Copy the numeric fields exactly from the record
(rounded to two decimals). Choose key_cue as the dimension with the largest initial disagreement.
Choose action: "pair with expert" if expected_success is below 0.5 and the executor was a novice,
otherwise "check" if expected_success is below 0.55, otherwise "proceed". Write text of at most 40
words that states only what the record supports. Answer only with JSON."""

G3_SCHEMA = {
    "type": "object",
    "properties": {"pattern": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
                   "expected_difficulty": {"type": "number"}, "expected_knowledge_need": {"type": "number"},
                   "expected_success": {"type": "number"},
                   "key_cue": {"type": "string", "enum": DIM_NAMES},
                   "action": {"type": "string", "enum": ACTIONS}, "text": {"type": "string"}},
    "required": ["pattern", "expected_difficulty", "expected_knowledge_need", "expected_success",
                 "key_cue", "action", "text"],
}


def g3_prompt(ep):
    f = lambda v: ", ".join(f"{x:.2f}" for x in v)   # noqa: E731
    return (f"Task pattern: {list(ep['pattern'])}\nExecutor experience: {ep['executor_experience']}\n"
            f"Dimensions: {DIM_NAMES}\nHuman initial expectation: [{f(ep['m_h0'])}]\n"
            f"AI initial expectation: [{f(ep['m_a0'])}]\nAgreed expectation after alignment: [{f(ep['m_star'])}]\n"
            f"expected_difficulty = agreed difficulty, expected_knowledge_need = agreed knowledge_need, "
            f"expected_success = agreed expected_success.")


def make_llm_writer(client):
    """A G3 writer with the same interface as kg.template_writer; its fields are checked by kg.check_fields."""
    def llm_writer(ep):
        parsed, _ = client.chat_json(G3_SYSTEM, g3_prompt(ep), G3_SCHEMA, PROMPT_VERSION)
        if not isinstance(parsed, dict):
            return {}
        parsed = dict(parsed)
        if isinstance(parsed.get("pattern"), list):
            parsed["pattern"] = tuple(parsed["pattern"])
        return parsed
    llm_writer.__name__ = f"llm_writer[{client.model}]"
    return llm_writer
