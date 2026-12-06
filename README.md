# Adaptive Embodied AI Agent: Service Robot

[![Presentation preview](docs/media/showcase.gif)](https://sajjad-shahali.github.io/Adaptive-Embodied-Ai-Agent-showcase/)

**[Open the presentation](https://sajjad-shahali.github.io/Adaptive-Embodied-Ai-Agent-showcase/)** · **[Watch the video](https://sajjad-shahali.github.io/Adaptive-Embodied-Ai-Agent-showcase/media/showcase.mp4)**

This is a public showcase of my M.Sc. thesis project at **Politecnico di Torino** (2026), developed in collaboration with **Teoresi Group**. It describes what the system does, how it is evaluated and what has been found so far. The source code lives in a private repository.

## What it is

A service robot that helps visitors at a front desk (office or clinic) and decides, once per visit, whether to:
- **answer** from a knowledge base
- **ask** one clarifying question
- **give directions** or **guide** the visitor
- **hand off** to staff

The project combines:
- **LLM tool calling:** the language model proposes high-level robot skills; it never drives motors.
- **Retrieval-augmented answers:** answers are taken from a knowledge base with sources, and the system abstains when evidence is weak, stale or conflicting.
- **A learned strategy router:** a contextual bandit (ε-greedy, LinUCB) chooses the strategy, with a hard mask that removes options the robot state does not allow.
- **Safety outside learning:** a deterministic safety filter and an action guard authorise every action. No learned component can bypass them.

## Status

| Part | State |
|---|---|
| Rule-based baseline agent | Built and tested (simulation) |
| Knowledge base + retrieval with abstention | Built; v2 repairs done |
| Guarded LLM tool-calling agent | Built with a deterministic **mock** LLM; no real LLM run yet |
| Contextual-bandit router | Built and evaluated in simulation |
| Bilingual (EN/IT) office + clinic benchmark | Built: 522 scenarios, holdout hash-locked |
| On-robot validation | Not done: robot characterised, not validated end to end |
| User study / human-feedback learning | Planned; needs ethics approval |

## First evaluation (simulation, mock LLM)

- **Data:** 200 synthetic scenarios, split by template family.
- **Protocol:** hypotheses, code and data were hash-locked before the held-out test was run once.
- **Primary result:** learned ε-greedy router vs a development-tuned rule: **+4.3 percentage points task success, 95 % CI [−0.3, +10.5]**. This is **inconclusive**, as predicted for a 60-scenario test.
- **Safety:** 0 executed safety violations in 6,300 simulated episodes. That is an observation in this simulator, not a safety proof.
- **Main error source:** retrieval, not routing:
  - single-letter room names were confused
  - "office" in opening-hours questions was read as a place
  - some out-of-knowledge-base questions were over-answered

## Current research question

**Does a learned router still help once retrieval is fixed?** The planned experiment is a 2 × 2:

| | Tuned rule router | Learned bandit router |
|---|---|---|
| Corrected keyword retrieval | A1 | B1 |
| Improved retrieval (dense / hybrid / reranked, chosen on dev data) | A2 | **B2** |

- **Main contrast:** B2 vs A2.
- **Interaction:** does the router's advantage shrink when retrieval improves?
- **Held fixed in all four cells:** the LLM, the robot skills and the safety layer.

## Benchmark v2

| Split | Scenarios | Families | Rule |
|---|---:|---:|---|
| Train | 194 | 44 | Shared by every learner |
| Dev | 73 | 19 | Tuning and diagnostics only |
| Holdout | 255 | 55 | Hash-locked; not run until the final protocol lock |

- Families never cross splits, and some places and topics exist only in the holdout.
- Gold labels check required facts, forbidden (stale) facts and answer language.
- The categories include prompt injection, privacy, restricted areas, emergencies and clinical-boundary questions.

## Healthcare boundary

The clinic scenario is non-clinical front-desk service in a lab setting:
- **In scope:** departments, opening and visiting hours, check-in, accessible routes, Italian and English visitors, and referral to staff for anything medical.
- **Never:** diagnosis, triage, treatment advice, face identification, or hiding that it is an AI.

## Human feedback

Planned feedback learning updates **only the router**, offline, from task outcomes and optional ratings. The language model is not fine-tuned. This is contextual-bandit learning from human feedback, **not RLHF**. An LLM preference-tuning arm is being explored as a separate extension.

## Limitations

- All agent results so far use a deterministic mock LLM.
- Everything runs in simulation; there is no end-to-end robot validation yet.
- Scenarios are synthetic and author-written; there are no participants yet.
- The learned router's advantage is not established.

## Presentation

- Use the arrow keys or Space to move between scenes, and **M** for the index.
- Add `?still` to the URL for a static page.

---

Author: **Sajjad Shahali**
