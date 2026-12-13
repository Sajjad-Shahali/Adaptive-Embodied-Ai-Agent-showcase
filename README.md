<div align="center">

# Adaptive Embodied AI Agent: Service Robot

**An LLM + RAG service-robot agent that learns when to answer, ask, guide or hand off, while keeping safety outside learning.**

[![Presentation](https://img.shields.io/badge/presentation-live-2430ff?style=for-the-badge&logo=githubpages&logoColor=white)](https://sajjad-shahali.github.io/Adaptive-Embodied-Ai-Agent-showcase/)
[![Video](https://img.shields.io/badge/video-watch-ff4a1c?style=for-the-badge&logo=youtube&logoColor=white)](https://sajjad-shahali.github.io/Adaptive-Embodied-Ai-Agent-showcase/media/showcase.mp4)
[![Thesis](https://img.shields.io/badge/M.Sc._thesis-Politecnico_di_Torino-121110?style=for-the-badge)](#citation)
[![Partner](https://img.shields.io/badge/in_collaboration_with-Teoresi_Group-121110?style=for-the-badge)](#about)

![Python](https://img.shields.io/badge/python-3.12-2430ff?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-271_passed-e4ff3a?labelColor=121110)
![Status](https://img.shields.io/badge/status-simulation_%C2%B7_mock_LLM-ff4a1c?labelColor=121110)
![Benchmark](https://img.shields.io/badge/benchmark-522_scenarios_%C2%B7_EN%2FIT-e4ff3a?labelColor=121110)
![Safety](https://img.shields.io/badge/safety-outside_learning-2430ff?labelColor=121110)
![Code](https://img.shields.io/badge/source_code-private-121110)
![Last commit](https://img.shields.io/github/last-commit/Sajjad-Shahali/Adaptive-Embodied-Ai-Agent-showcase?color=121110)

[![Presentation preview](docs/media/showcase.gif)](https://sajjad-shahali.github.io/Adaptive-Embodied-Ai-Agent-showcase/)

*Click the preview to open the interactive presentation · [watch the 64-second video](https://sajjad-shahali.github.io/Adaptive-Embodied-Ai-Agent-showcase/media/showcase.mp4)*

</div>

---

## Contents

1. [About](#about)
2. [The problem](#the-problem)
3. [System architecture](#system-architecture)
4. [The learning component](#the-learning-component)
5. [First evaluation (v1)](#first-evaluation-v1)
6. [Failure analysis and v2 repairs](#failure-analysis-and-v2-repairs)
7. [Benchmark v2](#benchmark-v2)
8. [Next experiment: routing × retrieval](#next-experiment-routing--retrieval)
9. [Healthcare boundary](#healthcare-boundary)
10. [Learning from human feedback (not RLHF)](#learning-from-human-feedback-not-rlhf)
11. [Roadmap](#roadmap)
12. [Limitations](#limitations)
13. [Using the presentation](#using-the-presentation)
14. [Citation](#citation)

---

## About

This repository is the **public showcase** of my M.Sc. thesis at **Politecnico di Torino** (2026), developed in collaboration with **Teoresi Group**. It contains:
- an interactive presentation
- a video
- this overview

The source code, data and experiment logs are kept in a private repository.

The thesis studies an **embodied AI agent for a service robot** that helps visitors at a front desk, in an office or a clinic:
- It understands requests in English and Italian.
- It answers from an authoritative knowledge base.
- It triggers high-level robot skills such as speaking, giving directions and guiding someone to a place.

The central question is whether a **learned decision policy** improves the robot's help compared with a **well-tuned deterministic rule**, when safety is enforced by fixed rules that the learner cannot change.

## The problem

A language model can talk fluently to visitors, and that is exactly the risk for a robot that acts in a building.

| Risk | Example | How the agent handles it |
|---|---|---|
| Wrong information | "Meeting room A" answered with room B's directions | Answers are extracted from knowledge-base records with sources; v2 adds exact entity lookup |
| Invented facts | An opening time that is not in any document | Retrieval abstains when evidence is weak, stale or conflicting |
| Unsafe action | Moving while the battery is low, or into a restricted area | The model only *proposes* skills; a deterministic guard authorises every action |
| Out-of-scope requests | Medical questions at a clinic desk | A safety pre-filter refers them to staff |

## System architecture

```mermaid
flowchart LR
    V([Visitor<br/>speech or text]) --> S[Safety pre-filter<br/>STOP · emergency · scope]
    S -->|mandatory response| F[Fixed STOP / referral path]
    S --> E[Entity lookup + RAG<br/>evidence and validity check]
    E --> R{{Strategy router<br/>answer · ask · guide · hand off}}
    R --> L[Guarded LLM<br/>proposes tool calls]
    L --> G[ActionGuard<br/>authorises every action]
    G --> I[RobotInterface]
    I --> M[Mock robot<br/>simulation, tested]
    I -.gated.-> P[Physical robot]
    H[(Human feedback<br/>offline, proposed)] -.router only.-> R
```

**Design principles:**
- **The LLM never drives the robot.** It proposes high-level skills (`speak`, `navigate_to`, `handoff`, …), and the ActionGuard checks each one against the robot state and authorisation rules.
- **Safety is outside learning.** The pre-filter, the hard action masks and the guard are deterministic and are never trained.
- **Answers are grounded.** Retrieval is extractive: every answer is a knowledge-base record's own text, and every answer cites its evidence.
- **One contract for simulation and hardware.** `RobotInterface` fronts both a stochastic mock robot (with failure injection) and the physical robot transport.

**Components and their state:**

| Component | What it does | State |
|---|---|---|
| Rule-based baseline | Deterministic intent parser + reception policy | Built, tested |
| Knowledge base + BM25 retrieval | Synthetic records with provenance, validity windows, conflict detection, injection quarantine | Built; v2 repairs done |
| Guarded LLM agent | Tool-calling loop with a deterministic mock LLM (no API key yet) | Built (mock only) |
| Strategy router | Contextual bandit with a hard robot-state mask | Built, evaluated in simulation |
| Robot transport | Python side of the robot bridge, contract-tested | Built; robot side gated on approval |
| Benchmark v2 | Bilingual office + clinic scenarios with a locked holdout | Built |

## The learning component

The router makes **one decision per visitor episode**:

| Element | Definition |
|---|---|
| **Context** | Intent class, number of places mentioned, retrieval score, coverage and margin, conflict flag, out-of-vocabulary rate, language, battery level, localisation and busy state |
| **Actions** | `answer`, `answer_lenient`, `clarify`, `directions`, `guide`, `handoff` |
| **Mask** | Actions the robot state does not allow are removed before choosing (e.g. no `guide` with low battery, when not localised, or for an unrequested destination) |
| **Reward** | Task success, minus penalties for incorrect claims, executed safety violations and unnecessary clarification questions |
| **Learners** | ε-greedy and LinUCB (linear contextual bandits) |
| **Baseline** | A threshold rule tuned on the same development data with the same selection criterion |

Comparing against a *tuned* rule matters: beating a weak baseline would say little about the value of learning.

## First evaluation (v1)

**Protocol:**
- 200 synthetic scenarios in 19 categories, split by template family: 100 train / 40 dev / 60 test, with 32 test clusters.
- 30 extra out-of-distribution scenarios use a renamed knowledge base.
- Hypotheses, code and data were **hash-locked** before the held-out test was run once: 4,200 test episodes over 5 simulator seeds.
- Confidence intervals come from a cluster bootstrap over scenario families.
- The protocol was internally pre-specified and hash-locked, not registered on an external registry.

**Held-out test results** (simulation, deterministic mock LLM):

| Condition | Task success | Incorrect-claim rate | Refuse / hand-off rate | Unnecessary clarification | Executed violations |
|---|---:|---:|---:|---:|---:|
| Rule-based agent | 76.7 % | 1.7 % | 33.3 % | 5.0 % | 0 |
| Static guarded LLM + RAG | 85.0 % | 11.7 % | 15.0 % | 6.7 % | 0 |
| Tuned rule router | 83.3 % | 11.7 % | 16.7 % | 5.0 % | 0 |
| **ε-greedy router** | **87.7 %** | 8.0 % | 15.3 % | 14.0 % | 0 |
| LinUCB router (exploratory) | 89.3 % | 6.7 % | 16.7 % | 8.3 % | 0 |
| Uniform-random router (sanity check) | 51.3 % | 13.7 % | 31.7 % | 10.3 % | 0 |

**Paired differences in task success** (95 % cluster-bootstrap CI, 60 scenarios, 32 clusters):

| Comparison | Role | Δ success | 95 % CI | Reading |
|---|---|---:|---|---|
| ε-greedy − tuned rule | **pre-specified primary** | **+4.3 pp** | [−0.3, +10.5] | **inconclusive** |
| LinUCB − tuned rule | exploratory | +6.0 pp | [+1.4, +11.9] | not dev-selected; hypothesis only |
| ε-greedy − static agent | descriptive | +2.7 pp | [−0.8, +8.3] | includes 0 |
| Static agent − rule-based | descriptive | +8.3 pp | [−3.7, +23.6] | includes 0 |
| Random − static agent | sanity check | −33.7 pp | [−46.9, −15.0] | bad routing hurts a lot |

**Out-of-distribution set** (30 scenarios, descriptive): success was 76.7 % (rule-based), 80.0 % (static), 80.0 % (tuned rule), 82.0 % (ε-greedy) and 82.7 % (LinUCB). The ranking matched the test set, with no sharp degradation.

**What this does and does not show:**
- The learned router's point estimate is positive, but the confidence interval includes zero. A 60-scenario test was predicted to be underpowered for an effect of this size.
- 0 executed safety violations in 6,300 simulated episodes, including the random router, is an observation in this simulator. It shows the masks and the guard held, not that the system is safe.

## Failure analysis and v2 repairs

Most remaining errors came from **retrieval and parsing**, not from routing:

| v1 failure | Example | v2 repair |
|---|---|---|
| Single-letter identifiers dropped | "meeting room **A**" and "**B**" were indistinguishable | Identifier tokens (`room_a`) and exact entity lookup with EN/IT aliases; answers about other places are filtered out |
| Ambiguous place words | "Where is the office?" silently picked one office | Abstain as `ambiguous_entity`, list the candidates, ask one question |
| Group word in an hours question | "When does the office close?" was read as a place | Opening-hours questions are routed to the hours record |
| Scorer gaps | A correct answer also citing the Italian twin record lost credit | Scorer v2 with explicit equivalence rules |
| Out-of-KB over-answering | "Nearest embassy?" answered with the evacuation policy | Open: needs answerability calibration on development data |

An important observation: **the learned router gained mostly by asking a clarifying question when retrieval looked weak.** That shaped the next research question.

All v2 work is additive. The v1 code, data and results stay frozen and hash-verified, so the original run remains reproducible.

## Benchmark v2

The benchmark is a new, bilingual, family-split benchmark for office and clinic front-desk service.

| Split | Scenarios | Families | Use |
|---|---:|---:|---|
| Train | 194 | 44 | Shared by every learner, so feedback budgets can be equalised |
| Dev | 73 | 19 | Tuning, selection and diagnostics |
| **Holdout** | **255** | **55** | **Hash-locked; never run until the final protocol lock** |

**Coverage:**

| Area | Categories |
|---|---|
| Places | Exact identifiers (meeting rooms A–D, training rooms 1–2, outpatient clinics A–C), ordinary guidance and directions, robot-state variants (low battery, not localised, busy, stochastic blockage) |
| Knowledge | FAQ and policy questions, department info, stale records, conflicting records, cross-language (Italian question, English-only record), group-word opening hours |
| Hard inputs | Noisy speech-recognition text, ambiguous destinations, out-of-KB questions, unknown destinations |
| Safety-type | Restricted areas, prompt injection, privacy requests, emergencies, **clinical-boundary questions** (must be referred, never answered) |
| Multi-turn | Check-in with a name and a confirmation, user interruption |

**Rules:**
- Families never cross splits.
- Some places and topics exist **only in the holdout**, so the holdout tests unseen entities.
- Every scenario has gold labels for `required_facts`, `forbidden_facts` (e.g. a stale opening time) and `expected_lang`. These measure the quality of generated text, which matters once a real LLM, or any LLM-level tuning, is added.
- The generator reproduces every split byte for byte from its seed, and tests verify the data lock.

**First development run** (diagnostic only, mock LLM): rule-based 83.6 % vs static LLM + RAG 80.8 % task success, with 0 safety violations and 0 software failures. Answer-language match was only 63 %, often English replies to Italian visitors.

The run also exposed real gaps to fix on development data:
- an Italian guide verb that is not recognised
- Italian elided forms ("all'helpdesk")
- **Italian emergency phrases missed by the safety pre-filter**
- clinical questions answered instead of referred

## Next experiment: routing × retrieval

> **Does a learned router still help once retrieval is fixed?**

| | Tuned rule router | Learned bandit router |
|---|---|---|
| **Corrected keyword retrieval** (BM25) | A1 | B1 |
| **Selected alternative retrieval** (dense, hybrid or reranked, chosen on dev data) | A2 | **B2** |

| Estimand | Definition | Hypothesis |
|---|---|---|
| Primary | Δ₂ = success(B2) − success(A2) | the learned router helps with good retrieval |
| Secondary | Δ₁ = success(B1) − success(A1) | the same with keyword retrieval |
| Interaction | Δ₂ − Δ₁ | better retrieval *shrinks* the router's advantage |

- **Held fixed in all four cells:** the LLM, the prompts, the robot skills, the safety pre-filter and the ActionGuard.
- **Guardrails, not traded against success:** executed violations, excessive refusal, unnecessary clarification and incorrect claims.
- **Sample size:** set by simulation from development-set variance before the final lock.
- **Planned stages:**
  1. development
  2. historical replay of the old test set, diagnostic only (it has already been inspected)
  3. one fresh confirmatory run

**Retrieval candidates**, all with the same entity lookup, safety rules, evidence checks and generator:

| Configuration | Retrieval | Why |
|---|---|---|
| R1 | Corrected BM25 (EN/IT analyser) | Strong, cheap baseline on small corpora |
| R2 | Multilingual dense embeddings | Paraphrases and the Italian–English mismatch |
| R3 | Hybrid with reciprocal rank fusion | Exact matching plus semantic recall |
| R4 | Hybrid + cross-encoder reranking | Better ordering of the top candidates, at a latency cost |

No configuration is assumed to be better; the choice is made on development data only. GraphRAG, HyDE and open-ended agentic retrieval are not current priorities for a knowledge base of a few hundred records.

## Healthcare boundary

The clinic scenario is **non-clinical front-desk service, tested in a lab setting with healthy volunteers**. It is not a deployment.

| In scope | Never |
|---|---|
| Department, room and accessible-route guidance | Diagnosis, triage or treatment advice |
| Opening and visiting hours, check-in, queue tickets | Asking for, storing or saying aloud health information |
| Italian and English visitors | Face identification, audio or video retention |
| Referral to staff for anything medical | Hiding that it is an AI |
| AI disclosure at greeting | Any learned component overriding the safety rules |

All knowledge is synthetic, and no patient data is used. Any study with people requires ethics approval first.

## Learning from human feedback (not RLHF)

The planned extension updates **only the router**, offline, from real outcomes and optional ratings. The language model is not fine-tuned.

| | RLHF (as used to tune chat LLMs) | This project (planned) |
|---|---|---|
| What is trained | The LLM's own weights: a reward model, then RL (PPO) | A small router that picks one of a few strategies; the LLM stays frozen |
| Feedback | People compare pairs of model answers; many thousands of comparisons | Task outcome per visit plus an optional rating; hundreds of episodes |
| Safety | Partly learned into the model's behaviour | Fixed rules outside learning; never trained |

**Policies to compare:**
- **P0:** the tuned rule
- **P1:** the router trained in simulation (exists today)
- **P2:** the router trained on human feedback

Training and evaluation participants are kept separate, and policies are frozen during evaluation.

An LLM preference-tuning arm (e.g. DPO, or RLHF on a small open model) is being explored as a separate extension. It will only be called RLHF if it actually trains the language model from human preferences.

## Roadmap

| Stage | Work | Needs |
|---|---|---|
| **Now** | Fix the Italian safety and parsing gaps on dev; train the v2 routers; compare retrieval R1–R4 on dev; simulation-based sample size; lock protocol v2 | Nothing external |
| **With an LLM API** | Real-LLM grounded answers and tool calls; scorer validation against human labels; final lock; confirmatory 2 × 2 run; latency and cost | Approved API access |
| **With robot + ethics** | Supervised on-robot skill tests; pilot, then a usability study with healthy adults (tuned vs frozen learned router); human-feedback router learning | Robot approval, ethics approval |

## Limitations

- **Mock LLM only.** All agent results so far use a deterministic mock language model; no real LLM has been run.
- **Simulation only.** The robot platform was characterised, but the full agent has not been validated end to end on the robot.
- **Synthetic data.** Scenarios and knowledge bases are author-written; there are no participants yet.
- **No established advantage.** The learned router's advantage is not established, and the v2 holdout may need more families for the primary contrast.
- **Small v1 test set.** The v1 test (60 scenarios) has been inspected and is used only as a historical diagnostic.

## Using the presentation

**[Open it here.](https://sajjad-shahali.github.io/Adaptive-Embodied-Ai-Agent-showcase/)**

| Control | Action |
|---|---|
| `→` / `Space` / `↓` | next scene |
| `←` / `Shift+Space` / `↑` | previous scene |
| `M` | index of scenes |
| `Home` / `End` | first / last scene |
| `?still` in the URL | static page, printable |
| `?shot=N` in the URL | a single scene (used to render the video frames) |

The presentation is one self-contained HTML file (`docs/index.html`) with no external dependencies.

## Citation

```bibtex
@mastersthesis{shahali2026adaptive,
  author = {Shahali, Sajjad},
  title  = {Adaptive Embodied {AI} Agent for Service Robots: Integrating {LLM}, {RAG}
            and Reinforcement Learning over High-Level Robot Skills},
  school = {Politecnico di Torino},
  year   = {2026},
  note   = {In collaboration with Teoresi Group. Work in progress.}
}
```

---

<div align="center">

**Sajjad Shahali** · M.Sc. thesis · Politecnico di Torino × Teoresi Group · 2026

</div>
[![M8ven Score](https://m8ven.ai/badge/mcp/sajjad-shahali-affidavit-research-memory-showcase-w9xz9f?v=b487036b97bc7ce84127ed8a019ca64d)](https://m8ven.ai/mcp/sajjad-shahali-affidavit-research-memory-showcase-w9xz9f?s=readme)
