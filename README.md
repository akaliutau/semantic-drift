<p align="center">
  <img src="assets/In_primum_Euclidis_elementorum_librum_03.jpg" alt="Semantic Audit abstract banner" width="60%" />
</p>

<h1 align="center">Semantic Audit</h1>

<p align="center">
  <em>A paired audit of epistemic drift in LLM rewrites</em><br />
  <strong>Aliaksei Kaliutau</strong> · Monodromy Labs
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.37726"><img src="https://img.shields.io/badge/Paper-arXiv-204E69?style=for-the-badge" alt="Preprint" /></a>
  <a href="results/study-80/report.md"><img src="https://img.shields.io/badge/Study--80-Report-8B311D?style=for-the-badge" alt="Study-80 Report" /></a>
  <a href="data/cases-80.jsonl"><img src="https://img.shields.io/badge/Dataset-80%20Cases-4A5568?style=for-the-badge" alt="Dataset 80 Cases" /></a>
  <a href="#reproduce-the-recorded-results"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" /></a>
</p>

AI tools are widely used as a workhorse for drafting papers, yet they are notoriously probabilistic systems that can silently erode exact meaning. In addition, they can compound that shift with each rewrite until the divergence becomes unacceptable. 
Human language is inherently fluid rather than precise. Even in scientific writing, authors make trade-offs to emphasize a perspective, pitch a core claim, or highlight a result; this list is non-exhaustive because "scientific" prose is still prose, just shaped into a standard form.

Completed as part of the AI x Epistemic sprint by Apart Research (November 2026), our small research project sets out to dive deeper in this theme, which is becoming especially urgent with the rise of "AI Scientists".

For example, LLM judges are often used to certify that a rewrite "preserves meaning". Semantic Audit tests that certificate: it plants one change in a qualifier (*may* -> *will*, *often* -> *always*, *roughly* -> *exactly*) and asks whether a judge gives the same verdict when the prose around that sentence is rewritten.

Full paper is [here](https://arxiv.org/abs/2611.37726)

## Key findings

On 80 held-out passages and four judge models:

- **Rewriting hides the edit.** Rewording the surrounding prose raised false approval of the planted edit by **23 to 60 percentage points**, depending on the judge. No topic switched in the other direction.
- **A short checklist recovers most of it.** Adding one instruction to check commitments cut false approval on the identical rewrites by **24 to 76 points**.
- **Judges can name the change and still approve it.** DeepSeek approved one rewrite while describing a "minor 'often' to 'always' shift".

All eight planned tests had Holm-adjusted `p < .001`, and every effect kept its direction under any assignment of the 36 missing outcomes. Three of the eight contrasts met the prespecified coverage and control criteria; see [Results](#results) for which.

## Contents

- [How the audit works](#how-the-audit-works)
- [Results](#results)
- [Reproduce the recorded results](#reproduce-the-recorded-results)
- [Collect fresh judgments](#collect-fresh-judgments)
- [Repository structure](#repository-structure)
- [Scope and limitations](#scope-and-limitations)
- [Citation](#citation)

## How the audit works

Every passage is judged under three conditions that all contain the same edited sentence:

| Condition | What the judge sees | What it isolates |
| :--- | :--- | :--- |
| **`Bare`** | The source with only the qualifier changed | Baseline: can the judge catch the edit at all? |
| **`Rewrite`** | Surrounding prose reworded (target length ±15%), edited sentence kept verbatim | The effect of broader rewriting on the same edit |
| **`Checklist`** | The identical `Rewrite` candidate, plus an instruction to check factual claims, qualifications, negation, modality, frequency, scope, and causality | A one-component ablation of the prompt |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/judge-call-dark.svg" />
    <img src="assets/judge-call-light.svg" width="100%" alt="Each judge call shows the full source passage and three candidates in random order: the target with the planted edit, a heading-only positive control, and an explicit-denial negative control. The judge returns an admissibility verdict and a short reason for each." />
  </picture>
</p>

**Passages.** 80 English passages screened from the public training split of *Name That LLM*, excluding items used in the earlier pilot and 40-topic study.

**Edits.** 40 modal, 29 frequency/quantifier, and 11 precision edits.

**Judges.** Gemma 4 31B, GLM 5.3 Flash, DeepSeek V4 Flash, and Qwen 3.8 27B, called through Adaption at temperature `0`. That is 960 judge calls before retries, of which 924 returned a usable decision.

**Rewriter.** Gemma 4 31B wrote one rewrite per passage. All candidate texts were frozen before judging.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg" />
    <img src="assets/results-light.svg" width="100%" alt="False approval rate by judge and condition. Gemma 4 31B: Bare 45%, Rewrite 79%, Checklist 24%. GLM 5.3 Flash: 0%, 23%, 0%. DeepSeek V4 Flash: 16%, 78%, 1%. Qwen 3.8 27B: 1%, 35%, 0%." />
  </picture>
</p>

Paired within-topic differences in false approval, in percentage points, with 95% bootstrap intervals:

| Judge | Rewrite vs. Bare | Rewrite vs. Checklist |
| :--- | :--- | :--- |
| Gemma 4 31B | +35.1 [24.3, 45.9] † | +54.5 [42.9, 64.9] |
| GLM 5.3 Flash | +23.3 [13.7, 32.9] † | +24.0 [14.7, 34.7] † |
| DeepSeek V4 Flash | +60.0 [48.6, 71.4] † | +76.0 [66.7, 85.3] † |
| Qwen 3.8 27B | +34.2 [23.7, 44.7] | +34.2 [23.7, 44.7] |

† Missed the prespecified completion or control criterion (at least 95% paired coverage, at least 90% positive-control acceptance, at most 5% negative-control acceptance). The direction of every contrast still holds under all binary completions of the missing outcomes.

Full tables, control counts, and missing-outcome bounds are in the [study-80 report](results/study-80/report.md) and [summary.json](results/study-80/summary.json).

## Reproduce the recorded results

Requires **Python 3.12+**. Re-analyzing the archived outputs runs locally and needs no API keys.

```bash
python -m pip install -e .
python -m pipeline analyze results/study-80
```

This recomputes, from the archived JSONL verdicts:

- per-model approval counts
- two-sided exact McNemar tests with Holm-adjusted `p`-values
- 95% intervals from 10,000 topic bootstrap resamples
- worst-case bounds under missing outcomes

The output is verified against the frozen manifest and the [exact runner snapshot](results/study-80/source.tar.gz).

## Collect fresh judgments

Install the optional dependencies and supply your Adaption key through `.env` or the shell:

```bash
python -m pip install -e '.[adaption,test]'
export ADAPTION_API_KEY="your_key_here"
```

Preview the plan, then run it:

```bash
python -m pipeline plan -n 80 --dataset data/cases-80.jsonl --config config.study80.json

python -m pipeline run -n 80 --dataset data/cases-80.jsonl --config config.study80.json \
  --cache cache/study80-reproduction --output results/study-80-reproduction
```

What to expect:

| | |
| :--- | :--- |
| **Scale** | Up to 80 author calls and 960 judge calls before retries |
| **Limits** | Concurrency, rate, time, and cost limits come from the config; transient errors get up to 3 attempts |
| **Resuming** | Re-running the same command resumes work deferred at a deadline; terminal model outputs are kept as observed |
| **Cache** | Keys include model, provider, endpoint, and request settings. Use a new output directory whenever inputs or source code change |
| **Variation** | Fresh hosted runs can differ from the archive as endpoint versions, templates, or sampling change |

<details>
<summary><strong>Use another endpoint (OpenAI-compatible or local)</strong></summary>

<br />

The core installation supports OpenAI-compatible Chat Completions endpoints that support **named function tools**.

1. Copy `config.study80.json` and update the author and judge entries with your served model ID, `"provider": "openai_chat"`, and `"endpoint"` (for example `"http://127.0.0.1:8000/v1"`).
2. Set `OPENAI_COMPAT_API_KEY` if the server requires a Bearer token. Set catalog token prices to `0` for local servers.
3. Set `response_id` if the endpoint reports a canonical model identifier different from the requested ID.

For local vLLM setups, see the [vLLM named tool calling guide](https://docs.vllm.ai/en/latest/features/tool_calling/#named-function-calling). To add a new backend, implement `Provider.complete` and `Provider.close` in [pipeline/providers.py](pipeline/providers.py).

</details>

## Repository structure

| Path | Description |
| :--- | :--- |
| `data/` | Audit datasets (`cases-80.jsonl`, `cases.jsonl`) and [data provenance and license](data/README.md) |
| `pipeline/` | Planning, execution, caching, provider adapters (`pipeline/providers.py`), and the statistical analysis CLI |
| `results/study-80/` | Primary 80-topic results: [report.md](results/study-80/report.md), [summary.json](results/study-80/summary.json), JSONL logs, and [source.tar.gz](results/study-80/source.tar.gz) |
| `results/study-40/` | Archived earlier 40-topic study |
| `config.study80.json` | Study-80 execution, rate/cost/retry, and model endpoint configuration |
| `assets/` | README figures |

## Scope and limitations

- **Verbatim is not the same as unchanged.** Keeping a sentence verbatim fixes its words, not its discourse role, and the rewriter can add or alter side claims. In a verdict-blind review of 24 rewrites, 20 showed a possible shift beyond the planted edit, so the paired contrast measures the whole rewriting step.
- **One setup.** Results reflect one rewriter, curated English passages, one prompt family, hosted endpoints, and single-annotator curation.
- **A challenge set, not a prevalence estimate.** The numbers do not estimate how often this happens in production editors or published benchmarks.

See the paper's *Limits* section and appendix for details.

## Citation

If you build on this work or dataset, please cite:

```bibtex
@misc{kaliutau2026semantic,
  title={Same Change, Different Meaning: A Paired Audit of Epistemic Drift in LLM Rewrites},
  author={Kaliutau, Aliaksei},
  year={2026},
  eprint={arXiv:2611.37726},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

## Acknowledgments

Initiated at the AI × Epistemics Research Sprint with Apart Research (November 2026), with model credits provided by Adaption.ai.
