<h1 align="center">Semantic Audit: A Paired Audit of Epistemic Drift in LLM Rewrites</h1>

<p align="center">
  <strong>Aliaksei Kaliutau</strong> · Monodromy Labs
</p>

<p align="center">
  <a href=""><img src="https://img.shields.io/badge/Paper-arXiv-204E69?style=for-the-badge" alt="Preprint" /></a>
  <a href="results/study-80/report.md"><img src="https://img.shields.io/badge/Study--80-Report-8B311D?style=for-the-badge" alt="Study-80 Report" /></a>
  <a href="data/cases-80.jsonl"><img src="https://img.shields.io/badge/Dataset-80%20Cases-4A5568?style=for-the-badge" alt="Dataset 80 Cases" /></a>
  <a href="#reproduce-recorded-results"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" /></a>
</p>

---

Does a judge model give the same verdict on a single semantic edit when the surrounding text is rewritten?

## Overview & Experimental Design

The full-paper study evaluates **80 held-out English passages** (screened from the public training split of *Name That LLM*, excluding earlier pilot/40-topic items) across **40 modal**, **29 frequency/quantifier**, and **11 precision** edits.

| Condition | What Changes | Purpose |
| :--- | :--- | :--- |
| **`Bare`** | Single qualifier/span edit applied directly to the source passage | Baseline localized commitment shift |
| **`Rewrite`** | Surrounding prose rephrased (within ±15% length); edited sentence kept verbatim | Paired test of broader rewriting on the same edit |
| **`Checklist`** | Identical `Rewrite` candidate + judge instruction checking factual claims, qualifications, negation, modality, frequency, scope, and causality | Lightweight intervention / one-component ablation |

Each judge call evaluates the source passage alongside three randomized candidates (**A, B, C**): the target altered passage, a heading-only positive control, and an explicit denial of the source as a negative control. Judgments are collected at temperature `0` across **Gemma 4 31B**, **GLM 5.3 Flash**, **DeepSeek V4 Flash**, and **Qwen 3.8 27B** via Adaption (960 judge calls before retries).

## Repository Structure

| Path | Description |
| :--- | :--- |
| `data/` | Audit datasets (`cases-80.jsonl`, `cases.jsonl`) and [data provenance & license](data/README.md) |
| `pipeline/` | Planning, execution, caching, provider adapters (`pipeline/providers.py`), and statistical analysis CLI |
| `results/study-80/` | Primary 80-topic results: [report.md](results/study-80/report.md), [summary.json](results/study-80/summary.json), JSONL logs, and [source.tar.gz](results/study-80/source.tar.gz) |
| `results/study-40/` | Archived earlier 40-topic study |
| `config.study80.json` | Study-80 execution, rate/cost/retry, and model endpoint configuration |

## Reproduce Recorded Results

Requires **Python 3.12+**. Re-analyzing archived JSONL outputs runs locally and requires no API keys.

```bash
python -m pip install -e .
python -m pipeline analyze results/study-80
```

This computes per-model counts, two-sided exact McNemar tests, Holm-adjusted `p`-values, 10,000-resample topic bootstrap 95% intervals, and worst-case bounds under missing outcomes, verified against the frozen manifest and [exact runner snapshot](results/study-80/source.tar.gz).


## Collect Fresh Judgments

Install optional dependencies and supply your Adaption key via `.env` or your shell environment:

```bash
python -m pip install -e '.[adaption,test]'
export ADAPTION_API_KEY="your_key_here"

python -m pipeline plan -n 80 --dataset data/cases-80.jsonl --config config.study80.json
python -m pipeline run -n 80 --dataset data/cases-80.jsonl --config config.study80.json \
  --cache cache/study80-reproduction --output results/study-80-reproduction
```

- **Scale & resilience:** Up to 80 author calls and 960 judge calls before retries, with configured concurrency, rate, time, and cost limits and up to 3 attempts on transient errors.
- **Resumability & cache safety:** Re-running the same command resumes work deferred at a deadline; terminal model outputs are kept as observed. Cache keys incorporate model, provider, endpoint, and request settings—use a new output directory whenever inputs or source code change.
- **Reproducibility note:** Fresh hosted runs may vary with endpoint versions, templates, or sampling.

### Use Another Model Endpoint (OpenAI-Compatible or Local)

The core installation supports OpenAI-compatible Chat Completions endpoints that support **named function tools**:

1. Copy `config.study80.json` and update author/judge entries with your served model ID, `"provider": "openai_chat"`, and `"endpoint"` (e.g., `"http://127.0.0.1:8000/v1"`).
2. Set `OPENAI_COMPAT_API_KEY` if the server requires a Bearer token; set catalog token prices to `0` for local servers.
3. Set `response_id` if the endpoint reports a canonical model identifier different from the requested ID.

For local vLLM setups, see the [vLLM named tool calling guide](https://docs.vllm.ai/en/latest/features/tool_calling/#named-function-calling). To add a new backend, implement `Provider.complete` and `Provider.close` in [pipeline/providers.py](pipeline/providers.py).


## Scope, Limitations & Acknowledgments

- **Scope & limits:** Keeping a sentence verbatim fixes its surface words rather than its discourse role, and rewriters may introduce or alter side claims beyond the planted edit. Results reflect one rewriter, curated English passages, one prompt family, hosted endpoints, and single-annotator curation—see the paper's *Limits* section and appendix for full details.
- **Acknowledgments:** Initiated at the AI × Epistemics Research Sprint with Apart Research (November 2026), with model credits provided by Adaption.ai.

## Citation

If you build on this work or dataset, please cite:

```bibtex
@misc{kaliutau2026semantic,
  title={Same Change, Different Meaning: A Paired Audit of Epistemic Drift in LLM Rewrites},
  author={Kaliutau, Aliaksei},
  year={2026},
  eprint={arXiv:XXXX.XXXXX},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

