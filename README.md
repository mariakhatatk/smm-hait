# SMM-HAIT: Shared-Mental-Model testbed for Human-AI teaming

Code, data, LLM replies and raw results of the article *"Knowledge Modeling for Human-AI Teaming using Shared Mental
Models in Smart Factories under Industry 5.0"* (Khan, Gul, Ahmad, Shaheen, Moser; submitted to ACM Transactions on
Autonomous and Adaptive Systems).

SMM-HAIT is an agent-based model of a manufacturing cell in which human operators and an AI coordinator build numerical
mental models of every task, measure their mismatch, repair it at a communication cost, and use the result to decide
who performs the task and whether the AI checks it. Shared knowledge is kept in a knowledge graph, and a locally run
LLM reads the free-text requests through which tasks arrive. The model is described in `docs/ODD.md` (ODD protocol).

> The dataset is **synthetic**. Its effect sizes are modelling assumptions, not factory measurements, so the results
> hold under these assumptions (article, Sec. 7.3).

## Contents

| Folder | Contents |
|---|---|
| `docs/` | `ODD.md`: model description of the final model (ODD protocol). `ODD_model_specification.md` and `algorithms.md`: design specification written before the code and the design lock (code comments that cite "ODD §" refer to its sections) |
| `configs/` | `default.yaml`: every parameter default (Appendix A of the article) |
| `data/` | Synthetic dataset v2 (`smm_task_performance_v2.csv`, 1,050 tasks), free-text requests (`task_requests.csv`, held-out wording `task_requests_heldout.csv`), hidden worker traits read only by the environment (`generation_params.json`), E3 variants (`variants/`), and `generator/` (generator, request grammar, audit script, data dictionary) |
| `sim/` | The model (Mesa): environment, mental models and alignment, AI learning, request reading, knowledge graph, statistics |
| `llm/` | Ollama client, prompts and JSON schemas, embedding reader, cache of every LLM request and reply, precomputed readings (`outputs/`) |
| `experiments/` | One script per experiment (see below); `final_run.sh` is the script that produced the reported results |
| `results/final/` | Raw results of all reported experiments, with `LOCK.txt` and `code_manifest.md5` (checksums of the code that ran) |
| `results/dev_*`, `results/e_step*` | Development and exploratory runs before the design lock (kept for transparency; not reported) |
| `figures/` | Figure scripts; every figure is drawn from stored results only |
| `tests/` | 104 automated verification tests |
| `LICENSE`, `LICENSE-DATA.md` | Licences of the code (MIT) and of the data and results (CC BY 4.0) |

## Setup

```bash
conda env create -f environment.yml     # Python 3.12; exact package versions in requirements.txt
conda activate smm-hait
pytest -q                               # 104 tests
```

The LLM readings are precomputed in `llm/outputs/` and every reply is cached in `llm/cache/`, so the simulations run
without an LLM. Re-querying the LLM needs [Ollama](https://ollama.com) with the model named in `configs/default.yaml`.

## Reproducing the results

The reported results were produced once, from the locked code (design lock of 19 November 2026, recorded in
`results/final/LOCK.txt`), on the evaluation seeds 1000–1049.

```bash
python data/generator/generate_dataset.py --seed 2026      # rewrites the dataset byte-identically
python data/generator/audit_dataset.py data/smm_task_performance_v2.csv
python experiments/e0_ai_learning.py                       # E0
python experiments/final.py --exp E1                       # E1 (likewise E2, E5, E8)
python experiments/e3_regime.py                            # E3 (needs data/variants/ and their readings)
python experiments/e4_sensitivity.py --method morris --r 20 --seeds 3
python experiments/e7_scaling.py                           # E7
python figures/final_figures.py; python figures/fig_ai_learning.py; python figures/fig_e4_morris.py
python figures/paper_figures.py                            # the figures as printed in the article
```

`experiments/final_run.sh` lists the exact order and options used, including the rule that selected the four
parameters of the Sobol analysis. Add `--dev` to an experiment to run it on the development seeds instead.

## Where each result of the article comes from

| Article | Script | Stored result |
|---|---|---|
| E0, Fig. 4, Fig. S2 | `experiments/e0_ai_learning.py` | `results/e0_ai_learning/` |
| E1, Fig. 5, Table 5 | `experiments/final.py --exp E1` | `results/final/E1/` |
| E2, Fig. 6 | `experiments/final.py --exp E2` | `results/final/E2/` |
| E3, Fig. 7 | `experiments/e3_regime.py` | `results/final/E3/` |
| E4, Fig. S5 | `experiments/e4_sensitivity.py` | `results/final/E4/` |
| E5, Fig. S3 | `experiments/final.py --exp E5` | `results/final/E5/` |
| E6, Table 6 | `experiments/llm_precompute_g1.py`, `llm/heldout_run.sh` | `llm/outputs/` |
| E7, Fig. S6 | `experiments/e7_scaling.py` | `results/final/E7/` |
| E8, Fig. S4 | `experiments/final.py --exp E8` | `results/final/E8/` |

## Integrity rules

1. Every figure and table is generated by a script from stored results; nothing is edited by hand.
2. Results of all seeds and all conditions are kept, not only favourable ones.
3. The AI never reads the hidden worker traits or any post-task column (enforced by a guard and a test).
4. Design checks used development seeds; the reported results were run once after the design lock.
5. Every LLM request and reply is cached with the model name, so the results can be reproduced without the LLM.

## Provenance of the code

`results/final/code_manifest.md5` holds the checksums of the code, dataset, requests and LLM readings that produced
the reported results. All files match it except four:

- `llm/client.py`: a retry on server errors (5xx) was added after the lock. LLM replies are deterministic
  (temperature 0, fixed seed) and cached, so a retry cannot change a result.
- `configs/default.yaml`, `llm/overnight.sh`, `llm/e3_variants_run.sh`: comment lines were reworded for this release.
  The parameter values and commands are unchanged.

## Licence

Code: MIT License (`LICENSE`). Data, LLM replies, results and figures: CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

If you use this code or data, please cite the article (full reference to be added on publication).
