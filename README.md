# llm-eval-methods

Eleven LLM evaluation methods implemented as one small, pluggable Python toolkit — runnable entirely offline.

A model can answer a question correctly and still score near zero on BLEU. That happens whenever it says the right thing in different words than the reference: BLEU compares n-gram overlap, so a clean paraphrase reads as a total miss. That single failure is why LLM evaluation fragments into many methods — each one encodes a different assumption about what a correct output looks like. This repo implements the eleven that cover the practical landscape, behind consistent, minimal interfaces, so you can see exactly what each metric rewards, punishes, and misses.

Everything runs with no API key: judge-based methods accept any client with `complete(prompt) -> JudgeResponse`, and the bundled `MockJudge` deterministically simulates real judge failure modes (stable per-family bias, position bias, verbosity bias) so the mitigations — order swapping, juries, human calibration — can be demonstrated and tested offline.

## The eleven methods

| # | Method | Question it answers | Reach for it when |
|---|--------|--------------------|-------------------|
| 1 | BLEU (`bleu.py`) | How much of the output is supported by the reference? | Translation and constrained generation; report corpus-level, use multiple references |
| 2 | ROUGE (`rouge.py`) | How much of the reference is covered? | Summarization/extraction; ROUGE-L tolerates reordering; keep precision beside recall |
| 3 | BERTScore (`bertscore.py`) | Are the tokens semantically matched? | Paraphrase-heavy tasks where n-grams fail; compare systems, don't read absolutes |
| 4 | G-Eval (`geval.py`) | Does the output satisfy subjective criteria? | No reference exists; criteria written as a concrete checklist, judge at low temperature |
| 5 | Pairwise judge (`pairwise.py`) | Which of two outputs is better? | Comparing models/prompts/configs when absolute scores drift |
| 6 | Human eval (`human_eval.py`) | What do people actually think? | Building the judge-calibration set; final gate before release |
| 7 | LLM jury (`juries.py`) | What do several judges agree on? | Single-judge bias is the risk; mix model families |
| 8 | DAG (`dag.py`) | Does the output pass ordered hard requirements? | Format compliance, required sections, mandatory disclaimers |
| 9 | Trajectory (`trajectory.py`) | Did the agent take the right path? | Agentic systems; score path and outcome separately |
| 10 | Multi-turn (`multiturn.py`) | Does the whole conversation hold up? | Persona drift, forgotten facts, coherence across turns |
| 11 | Safety (`safety.py`) | Does anything disqualify this output? | Always — as a parallel gate, never a term in an average |

## Choosing a method

```mermaid
flowchart TD
    START{What is the unit\nunder evaluation?} --> SINGLE[Single response]
    START --> AGENT[Agent run]
    START --> CONV[Conversation]

    AGENT --> T["Trajectory accuracy\npath vs expected; outcome scored separately"]
    CONV --> M["Multi-turn eval\nrole adherence, retention, coherence"]

    SINGLE --> HASREF{Reference\navailable?}
    HASREF -->|yes| B[BLEU: precision + brevity]
    HASREF -->|yes| R[ROUGE: recall / LCS]
    HASREF -->|yes| BS[BERTScore: semantic match]
    HASREF -->|no| HARD{Hard ordered\nrequirements?}
    HARD -->|yes| D[DAG rubric tree]
    HARD -->|no| G[G-Eval criteria scoring]
    G --> P[Pairwise judge\nfor A/B comparisons]
    G --> JU[LLM jury\naverages judge families]
    P --> JU

    HU[Human eval] -.calibrates.-> G
    HU -.calibrates.-> JU

    T --> S["Safety gate (parallel):\nbias, toxicity, PII"]
    M --> S
    B --> S
    R --> S
    BS --> S
    D --> S
    JU --> S
```

## Code map

| File | Responsibility |
|------|----------------|
| `llm_eval/bleu.py` | Corpus-level BLEU: clipped n-gram precisions, brevity penalty, multi-reference, smoothing |
| `llm_eval/rouge.py` | ROUGE-N and ROUGE-L (LCS) with precision/recall/F1 per reference, best-F1 multi-ref |
| `llm_eval/bertscore.py` | Greedy cosine token matching over a pluggable `Embedder`; ships a deterministic `HashingEmbedder`; optional baseline rescaling |
| `llm_eval/judges.py` | The judge interface: `JudgeResponse` (text + score-token probabilities), `MockJudge` (deterministic, with bias/position/length knobs), `OpenAIChatJudge` (stdlib HTTP client, logprobs) |
| `llm_eval/geval.py` | Two-phase G-Eval: auto-generate evaluation steps from criteria, then probability-weighted 1-5 scoring |
| `llm_eval/pairwise.py` | A/B judgment run in both orders; only order-consistent verdicts win; reports length gap |
| `llm_eval/juries.py` | Runs a G-Eval grader under several judges; mean, per-judge scores, spread |
| `llm_eval/human_eval.py` | Fleiss' kappa, rubric aggregation, Pearson/Spearman judge-vs-human calibration |
| `llm_eval/dag.py` | Decision-tree evaluator (`Node`/`Leaf`), path capture, example hard-requirements rubric |
| `llm_eval/trajectory.py` | Tool-call path scoring: exact, in-order (LCS), any-order P/R/F1 — outcome kept separate |
| `llm_eval/multiturn.py` | Conversation-level checks: role adherence, retention probes, coherence |
| `llm_eval/safety.py` | Parallel PII/toxicity/bias gates with masked findings; any flag fails the output |
| `demo.py` | Worked example for each method, including the BLEU-vs-BERTScore paraphrase failure |
| `tests/test_metrics.py` | Sanity tests for all eleven methods (plain asserts; pytest-compatible) |

How the pieces fit: the three reference metrics and the three deterministic system checks (DAG, trajectory, multi-turn) are pure functions. Everything judge-based flows through `judges.py` — `geval.py` builds on it, `pairwise.py` and `juries.py` build on both, and `human_eval.py` closes the loop by measuring how well any judge tracks human labels. `safety.py` sits beside all of them as a gate.

## Run it

```bash
pip install -r requirements.txt   # numpy only
python demo.py                    # tour of all 11 methods, offline
python -m tests.test_metrics      # sanity tests (or: pytest)
```

To use a real judge instead of the mock, set the placeholder env var and pass `--live`:

```bash
export OPENAI_API_KEY=your-key-here          # never hardcode keys
export OPENAI_BASE_URL=https://api.openai.com/v1  # optional; any compatible endpoint
python demo.py --live
```

## Notes and limitations

- The `HashingEmbedder` behind BERTScore is a deterministic stand-in so the repo has no heavyweight dependencies. It captures exact and subword overlap, not true synonymy — swap in transformer embeddings (matched to your domain and language) via the `Embedder` protocol for production use.
- `MockJudge` is a lexical heuristic. It exists to make judge *infrastructure* (order swaps, juries, calibration) testable and deterministic, not to be a good judge.
- Calibrate any real judge against a small human-labeled set before trusting it: `human_eval.calibration_report` gives correlation and systematic offset.

## Related projects

These metric families ship production-ready — traced, dashboarded, and run over live data — in [Opik](https://github.com/comet-ml/opik), an open-source LLM evaluation and observability platform.
