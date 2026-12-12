# Behavioral Attention Score (BAS)

A synthetic classroom simulation for evaluating attention scoring and tutoring interventions.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/saminadamn/behavioral-attention-score)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen)](https://github.com/saminadamn/behavioral-attention-score)
[![License](https://img.shields.io/badge/license-TBD-lightgrey)](https://github.com/saminadamn/behavioral-attention-score)

> **Research software.** This project works entirely with synthetic classroom data. It does not model or diagnose any real individual or clinical condition.

---

## Overview

This project simulates classroom learning sessions using synthetic students with different attention patterns.

For every interaction, it computes a Behavioral Attention Score (BAS), estimates a reward, and decides whether a tutoring intervention should be given. The pipeline is deterministic and reproducible: a given seed always produces the same dataset, scores, and decisions.

It was built as the codebase behind a B.Tech thesis on adaptive tutoring for ADHD-aware education.

## Motivation

Real classroom data is hard to collect because of privacy and ethical constraints. This project generates synthetic classroom interactions so attention-scoring and intervention strategies can be developed and evaluated before real data is available. Every generative assumption lives in a versioned config, so any dataset can be regenerated exactly from its seed.

## Key Features

- **Reproducible pipeline** — a single seed regenerates an identical dataset, BAS trajectory, reward trajectory, and intervention plan.
- **Five student archetypes** — Consistently Focused, Gradually Fatigued, Highly Distractible, Highly Impulsive, and Recovering Learner, each implemented as its own strategy class.
- **Attention score with temporal smoothing** — feature extraction, normalization, and evidence combination are separate, inspectable stages rather than one opaque formula.
- **Decomposed reward model** — performance, behavior, and intervention cost are tracked separately so each can be analyzed or ablated independently.
- **Rule-based intervention engine** — eight policies (hints, concept review, difficulty reduction, motivational prompts, breaks, encouragement, question reframing, no intervention), each with a traceable trigger reason. Not a trained RL policy — see `docs/EXPERIMENTAL_DQN.md` for why, backed by an actual offline-DQN prototype rather than an assertion.
- **LangGraph orchestration** — the pipeline runs as a checkpointable, resumable workflow.
- **Stress-tested** with datasets of 100,000+ interactions, alongside a full unit and integration test suite (480 tests).

## What's here

- Synthetic classroom simulator
- Attention scoring engine (BAS)
- Rule-based intervention engine
- Reproducible evaluation pipeline
- LangGraph-based orchestration layer

## Architecture

```
Config → Students → Prompts → Responses → Behavior → Sessions → Dataset
                                                                    ↓
                                              Classifier ←→ BAS → Reward → Intervention → LangGraph
```

Each step is a deterministic function call over the dataset. LangGraph only adds control flow (routing, looping, checkpointing) on top — it doesn't compute anything itself. Full diagrams are in `docs/ARCHITECTURE.md`.

## Repository Structure

```
dataset_generator/
    config/          # GeneratorConfig, defaults, fingerprinting
    models/          # Student, Prompt, Response, Session, Dataset schemas
    generators/       # Student, prompt, response, behavior, session generation
    pipeline/         # Dataset assembly, validation, statistics, export
    classifier/       # Attention-state classifier
    bas/              # Behavioral Attention Score engine
    reward/           # Reward model
    intervention/      # Intervention engine
    orchestration/     # LangGraph workflow
    evaluation/        # Benchmarks, ablations, sensitivity sweeps
    rl_experimental/   # Offline Double DQN + PER + LSTM prototype, plus
                       #   offline/ (CQL, IQL, Discrete BCQ) — not used by default
    experiment_reproducibility.py   # Global seeding, package/version logging
    experiment_appendix.py          # Multi-seed stats, significance tests, error analysis

run_experiment.py          # One-command pipeline + figures/reports (outputs/)
run_comparison_study.py    # Reproducibility, baselines, RL, deep learning (outputs_comparison/)
run_appendix_analysis.py   # Ablation, sensitivity, seeds, significance, errors (outputs_appendix/)

tests/    # Unit, integration, and stress tests
docs/     # Architecture, pipeline, orchestration, API, testing, design notes
web/      # index.html (interactive demo), try.html (classify an answer),
          #   dashboard.html (real-engine dashboard), validation.html
          #   (construct validity), experimental_rl.html (offline-RL explainer)
```

## Screenshots

**Landing page** (`web/index.html`) — deterministic client-side simulation arena, thesis implementation stats, and student archetype cards:

![Landing page](docs/screenshots/landing_page.png)

**Try It** (`web/try.html`) — a five-question assessment. Pick a school level, then for
each question either choose one of five written responses or speak the answer aloud. Every
answer is scored, the running attention score is chained across the five turns, and the
page ends with a student report: score trajectory against the support-tier bands, the
split across Focused / Distracted / Impulsive, variability (IIV), and the tier reached.

Per-answer classifications are precomputed by the live classifier
(`backend/scripts/export_try_data.py` in `ADHD-behavioral-attention-score`) and shipped as
`web/data/try.json`, because the topic-shift feature needs a sentence-transformer that
cannot run in the browser. The turn-to-turn chaining *is* computed in the page, because a
turn's reward depends on the state before it; the reward matrix, confidence floor, score
bounds and tier cutoffs are exported into `try.json` straight from `reward_modeler` and
`bas_tracker`, so the arithmetic matches the backend rather than copying numbers that
could drift.

![Try It](docs/screenshots/try_it.png)

Each question offers five responses — on task, off topic, rushed, repetitive and
unfinished — with the speak panel beside them, so the same question can be answered either
way and both feed the same chain.

![Try It — question and spoken answer](docs/screenshots/try_it_speech.png)

After each answer the page shows every feature against the threshold it was tested on, and
says so when the classifier disagrees with how the answer was written. A reply that opens
on topic and then derails is called Focused: topic shift is computed from one embedding of
the whole reply, so the on-topic opening pulls the score back under the 0.55 cutoff.
Latency crossed its threshold and was outvoted.

![Try It — feature breakdown](docs/screenshots/try_it_explained.png)

Two limits are visible rather than hidden. The repetition rule fires above 0.5, but the
score is repeats divided by length, so the nine repetitive answers land between 0.083 and
0.429 however often words recur — on a realistic sentence the rule cannot fire, and the
page claims no expected label for them. And when the five answers tie, the report says
"Mixed" instead of naming a winner on a 2–2–1 split.

![Try It — student report](docs/screenshots/try_it_report.png)

**Speak the answer** sends a clip to Saaras v4 through the FastAPI backend, which holds the
Sarvam key — a static page cannot. The reply is transcribed with fillers kept (`verbatim`)
and separately translated to English, so a Hindi answer runs through the existing
English-only encoder unchanged. Point the page at a deployed backend with `?api=<url>`;
without one, the speak panel reports the backend is offline and the written options still
work. The three sample clips in `web/audio/` are synthesised with Sarvam TTS, not
recordings of children.

Disfluency and pause ratio are reported but deliberately not scored: a filler-heavy clip
has a disfluency rate of 0.188 and double the pause ratio of the fluent version, and the
classifier still returns Focused at 93% — the same label it gives the clean answer. No
threshold for either measure has been validated on real classroom audio.

**Real engine dashboard** (`web/dashboard.html`) — every chart and number computed by the actual Python pipeline and exported as a static artifact:

![Real engine dashboard](docs/screenshots/dashboard.png)

**Experimental RL explainer** (`web/experimental_rl.html`) — plain-language walkthrough of the offline-RL comparison (Double DQN vs. CQL/BCQ) and why the rule engine stays the deployed default:

![Experimental RL explainer](docs/screenshots/experimental_rl.png)

## Installation

```bash
git clone https://github.com/saminadamn/behavioral-attention-score.git
cd behavioral-attention-score
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+. Core dependencies: `pydantic`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `langgraph`, `matplotlib`.

## Quick Start

```bash
pytest -q                   # run the full test suite
pytest -q -k "not stress"   # skip the 100k+ stress tests
```

## One-Command Experiment

`run_experiment.py` runs the full pipeline end-to-end — dataset generation,
BAS, reward, intervention planning, and classifier training/evaluation —
and writes a complete, thesis-ready results bundle to `outputs/`:

```bash
python run_experiment.py                                        # defaults: 60 students, 4 sessions each
python run_experiment.py --students 500 --sessions 15            # larger run
python run_experiment.py --model gradient_boosting --calibration isotonic
```

```
outputs/
    datasets/   synthetic_dataset.csv, metadata.json
    models/     classifier.joblib, preprocessor.joblib
    figures/    confusion_matrix.png, roc_curve.png, pr_curve.png,
                calibration_curve.png, feature_importance.png,
                bas_distribution.png, attention_state_distribution.png,
                student_profile_distribution.png,
                intervention_distribution.png, transition_heatmap.png
    reports/    metrics.csv, per_class_metrics.csv,
                classification_report.txt, experiment_summary.md/.json
```

Every number in `experiment_summary.md` carries the run's config
fingerprints, so a reported figure can always be traced back to the exact
seed and configuration that produced it. As with everything else in this
repository: the classifier trains on simulator-generated labels, so its
metrics describe how well it recovers the generator's own rule — not
real-world diagnostic accuracy.

## Comparison Study (Reproducibility, Baselines, RL, Deep Learning)

`run_comparison_study.py` runs a second, complementary study: real,
causal baseline-policy comparisons (Rule-Based vs. No-Intervention vs.
Random — each one actually drives session generation, not a reused static
reward), the full RL family (Vanilla/Double/Double+PER/DRQN plus CQL/IQL/
BCQ) evaluated offline, and a classifier deep-learning comparison
(Logistic Regression, Random Forest, MLP, LSTM):

```bash
python run_comparison_study.py --students 40 --sessions 3
```

writes `outputs_comparison/<timestamp>/{reproducibility.json,
baseline_policy_table.csv, rl_evaluation_table.csv,
classifier_comparison_table.csv, models/}`. See `docs/COMPARISON_STUDY.md`
and `docs/DEEP_LEARNING_COMPARISON.md` for the full writeup.

`run_appendix_analysis.py` covers the thesis appendix (ablation study,
reward-weight sensitivity, multi-seed statistics, significance testing,
and confusion-matrix error analysis):

```bash
python run_appendix_analysis.py --students 30 --sessions 3
```

writes `outputs_appendix/<timestamp>/{ablation_table.csv,
sensitivity_need_threshold.csv, sensitivity_reward_weight.csv,
seed_analysis.csv, significance_tests.csv, confusion_full_features.csv,
confusion_restricted_features.csv, error_analysis.md}`. See
`docs/APPENDIX_ANALYSIS.md` for the full writeup, and
`docs/PHASE_ROADMAP.md` for what's still scoped but not built
(hyperparameter grid sweeps, Transformer, and beyond).

## Example Usage

Run the full pipeline through the orchestration layer:

```python
from dataset_generator.orchestration import build_graph, compile_graph, new_workflow_state

graph = build_graph(student_count=5, sessions_per_student=2)
compiled = compile_graph(graph)
result = compiled.invoke(new_workflow_state())

print(f"Sessions processed: {len(result['session_outputs'])}")
print(f"Tutor actions generated: {len(result['tutor_actions'])}")
```

Or call each engine directly:

```python
from dataset_generator.config import default_config
from dataset_generator.generators import generate_students, generate_sessions
from dataset_generator.pipeline import build_dataset_artifact
from dataset_generator.bas import BASEngine
from dataset_generator.reward import RewardEngine
from dataset_generator.intervention import InterventionPlanner
from dataset_generator.utils import build_rng_streams

config = default_config()
streams = build_rng_streams(config.seed)
students = generate_students(config, streams)[:5]
sessions = generate_sessions(config, students, sessions_per_student=2,
                              rng_streams=build_rng_streams(config.seed))

dataset = build_dataset_artifact(config, students, sessions)
bas = BASEngine().compute(dataset)
reward = RewardEngine().compute(dataset, bas)
intervention = InterventionPlanner().plan(dataset, bas, reward)

print(intervention.statistics.intervention_rate)
```

## Configuration

Every parameter lives in a single typed `GeneratorConfig` (`dataset_generator/config/schema.py`). `default_config()` returns a ready-to-use instance, and every section — student profiles, prompt curriculum, response generation, behavior distributions, attention-state transitions — can be overridden independently. Each config has a fingerprint (SHA-256 hash) stored in downstream artifacts so a dataset's provenance is always traceable.

## Testing

One test module per package, covering unit behavior, end-to-end integration, determinism checks, and 100,000+-scale stress tests.

```bash
pytest -q                              # everything
pytest -q -k "not stress"              # fast path
pytest tests/test_orchestration.py -v  # orchestration only
```

See `docs/TESTING.md` for full coverage details and current runtimes.

## Documentation

- `docs/ARCHITECTURE.md` — per-module design and tradeoffs
- `docs/PIPELINE.md` — end-to-end data flow
- `docs/ORCHESTRATION.md` — LangGraph workflow, checkpointing, and recovery
- `docs/EVALUATION.md` — benchmarks, ablations, and sensitivity analysis
- `docs/EXPERIMENTAL_DQN.md` — the offline Double DQN + Prioritized Replay + LSTM prototype, and why it isn't the default
- `docs/OFFLINE_RL.md` — CQL, IQL, and Discrete BCQ: three algorithms purpose-built for offline data, with measured effects
- `docs/RL_FORMALIZATION.md` — formal MDP/Bellman/Double-DQN/PER/LSTM/CQL/IQL/BCQ notation, a worked reward calculation, and references for the hand-set reward weights
- `docs/COMPARISON_STUDY.md` — reproducibility, real causal baseline-policy comparison, and RL evaluation tables
- `docs/DEEP_LEARNING_COMPARISON.md` — Logistic Regression/Random Forest/MLP/LSTM classifier comparison
- `docs/APPENDIX_ANALYSIS.md` — ablation study, reward-weight sensitivity, multi-seed statistics, significance testing, and confusion-matrix error analysis
- `docs/ROBUSTNESS_AUDIT.md` — an adversarial-case audit of the BAS scorer that found and fixed a latency blind spot (the engine had no notion of a response being premature *for the question asked*, only fast relative to the student's own baseline), with before/after scores and regression coverage
- `docs/PHASE_ROADMAP.md` — hyperparameter grid sweeps, Transformer, and beyond: scoped, not yet built
- `docs/API.md` — public API reference
- `docs/TESTING.md` — test philosophy and coverage
- `docs/DESIGN_DECISIONS.md` — engineering decisions and alternatives considered

## Continuation: BAS II (Clinical Stress-Testing)

This simulator and the offline-RL comparison above were the Minor Project
(Semester 6) deliverable. The follow-on project,
[**ADHD-behavioral-attention-score**](https://github.com/saminadamn/ADHD-behavioral-attention-score),
takes the separate, *live* FastAPI + Next.js classifier (not this repo's
synthetic simulator) and clinically stress-tests it against constructs drawn
from a standard ADHD assessment instrument. That work found and fixed three
failure modes — a classifier blind spot to repetitive/incomplete responses,
no sense of response latency relative to question complexity, and a reward
model that weighted low-confidence classifications the same as high-confidence
ones — each verified with a regression test (48 tests total) and documented in
that repo's `docs/model_limitations.md` and `docs/questionnaire_validation.md`.

## Roadmap

- Public dataset release (CSV/JSONL/Parquet + manifest)
- Persistent (SQLite-backed) checkpointing for cross-process resume
- Full hyperparameter grid sweeps and a Transformer sequence encoder (`docs/PHASE_ROADMAP.md`)
- Off-policy evaluation for CQL/IQL/BCQ against the rule engine on expected return, not just action agreement
- Real, ethically-governed classroom data as a prerequisite for any deployment claim beyond simulation

## License

TBD — to be finalized before public release.

## Acknowledgements

Built as part of a B.Tech thesis project. Orchestration built on [LangGraph](https://github.com/langchain-ai/langgraph); statistical modeling via `numpy`/`scipy`; classification via `scikit-learn`; data modeling via `pydantic`.
