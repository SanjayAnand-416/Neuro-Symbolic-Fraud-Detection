# HYDRA-MuleNet / NSFD-Mule
## Neuro-Symbolic Fraud Detection for Robust Mule Account Detection

> **Reproducibility status (July 2026):** the supported execution path is
> `python run_hydra.py --config configs/default.yaml`. Install with
> `pip install -e '.[dev,graph,boosters,deep-learning]'`, keep data in
> `data/raw/`, and run `pytest` before training. Historical experiment reports
> are retained for context only; do not compare their metrics until a run is
> reproduced with the recorded configuration and leakage-safe validation.

**Team Parachute**  
**Hackathon:** Reserve Bank Innovation Hub x Tryst, IIT Delhi — MuleHunter Hackathon  
**Institution:** Amrita Vishwa Vidyapeetham, Coimbatore  
**Team Lead:** Sanjay Anand M  
**Team Members:** Shantharam P, Tejeshwar C. D. R., Mohana Krishnan M. V.

---

## Executive Summary

Mule-account detection is not just a binary classification problem. In real banking systems, mule behavior is **dynamic, weakly expressed, relational, and often hidden inside otherwise normal-looking activity**. An account may appear harmless when viewed only through static profile fields, but become suspicious when examined through its **timing patterns, transaction behavior, connectivity structure, and contextual relationships**.

This project addresses that challenge through a **two-level architecture**:

- **HYDRA-MuleNet** — the **implemented, evaluated, feature-centric pipeline** used for competition results.
- **NSFD-Mule** — the **target Neuro-Symbolic Fraud Detection architecture**, designed as the broader research direction for real-life fraud intelligence.

This distinction is important:

- **HYDRA-MuleNet** demonstrates what can be built, validated, and measured strongly **today**.
- **NSFD-Mule** defines what the system should evolve into **next** when the goal is not only scoring, but also **reasoning, explanation, adaptation, and investigator support**.

The implemented system converts fragmented banking data into a **trusted account-centered analytical layer**, engineers **static, temporal, behavioral, and graph/network features**, applies **leakage-aware safeguards** such as red-herring removal and adversarial validation, trains a **multi-model ensemble**, and finally predicts both:

1. **Account-level mule risk**, and  
2. **Suspicious activity windows** for temporal localization.

The broader research thesis of the project is that effective mule hunting should combine:

- **Neural learning** for hidden pattern discovery,
- **Temporal modeling** for behavior evolution,
- **Graph intelligence** for relational risk,
- **Symbolic knowledge** for fraud concepts, reasoning, and explanation,
- **Adaptive evolution** for concept drift and changing fraud strategies.

This repository therefore represents both a **high-performing practical AML pipeline** and a **research-grade fraud-intelligence direction**.

---

## Why This Problem Matters

Mule accounts are operational intermediaries in financial fraud. They are used to receive, move, layer, and disperse illicit funds, often blending into legitimate transactional ecosystems. Detecting them is difficult because:

- mule behavior **changes over time**,
- suspicious signals are often **weak or fragmented**,
- some features are **misleading shortcuts** rather than true behavioral evidence,
- suspiciousness often emerges only when **multiple views** are considered together.

A static rules-only or profile-only system is therefore insufficient. Real mule detection requires a system that can:

- learn subtle patterns,
- capture temporal shifts,
- recognize relational structures,
- avoid fragile dataset shortcuts,
- remain useful as fraud tactics evolve.

That is the core motivation behind the Neuro-Symbolic Fraud Detection framing in this project.

---

## Core Research Idea

The central idea of this work is **Neuro-Symbolic Fraud Detection**.

In this project, that means combining two complementary kinds of intelligence:

### 1. Learning-Based Intelligence
Useful for:
- detecting hidden behavioral patterns,
- learning from high-volume transaction data,
- ranking suspicious accounts,
- modeling temporal and relational irregularities.

### 2. Knowledge-Based Intelligence
Useful for:
- representing fraud-relevant entities and roles,
- organizing domain concepts in structured form,
- validating suspicious hypotheses in context,
- improving explanation, coherence, and adaptability.

Instead of treating mule detection as only “fraud / not fraud,” this work treats it as a **behavioral-intelligence problem**. The goal is not just to assign a score, but to move toward a system that can eventually:

- **detect**,
- **reason**,
- **explain**,
- **localize suspicious periods**,
- **adapt when fraud behavior changes**.

---

## What Was Actually Built

The project produced two complementary architectural outcomes.

### A. HYDRA-MuleNet — Implemented Evaluation Pipeline
This is the practical system used to produce the reported competition results.

It focuses on:
- disciplined data modeling,
- feature engineering,
- leakage-aware validation,
- ensemble learning,
- suspicious-window localization.

### B. NSFD-Mule — Base Neuro-Symbolic Research Architecture
This is the broader research architecture proposed for real-life mule hunting.

It extends the practical pipeline toward:
- symbolic knowledge modeling,
- fraud ontology and knowledge graph reasoning,
- multi-view representation learning,
- neuro-symbolic fusion,
- explanation support,
- continual learning and evolution.

**Important note:** the official competition metrics come from **HYDRA-MuleNet**, not from the full NSFD-Mule architecture. NSFD-Mule is the **target research direction**, not a falsely claimed implemented production stack.

---

## Architecture at a Glance

### Practical Present
**HYDRA-MuleNet** is a feature-centric, leakage-aware anti-money-laundering pipeline that transforms raw banking data into:
- mule-risk scores,
- suspicious activity windows,
- evaluation artifacts and audit outputs.

### Research Future
**NSFD-Mule** is a neuro-symbolic fraud-intelligence architecture that combines:
- entity resolution,
- fraud ontology,
- knowledge graph,
- multi-view representations,
- neural detection,
- symbolic reasoning,
- neuro-symbolic fusion,
- investigator support,
- continual learning.

Together, these two views show both the **current strength of the project** and its **most meaningful future direction**.

---

## Architecture Diagram 1 — NSFD-Mule (Target Neuro-Symbolic Fraud Detection Architecture)

```mermaid
flowchart TB
    T[Transactions] --> CER[Canonical Event Store & Entity Resolution]
    A[Accounts] --> CER
    C[Customers] --> CER
    CP[Counterparties] --> CER
    BC[Branches / Channels] --> CER
    DG[Devices / IPs / Geography] --> CER
    CM[Complaints / Contextual Signals] --> CER

    CER --> KCORE[Knowledge Layer\nFraud Ontology + Knowledge Graph + Soft Rules + Weak Labels + Explanation Templates]

    KCORE --> MV[Multi-View Representation Layer]
    MV --> SEV[Static Entity View]
    MV --> ATG[Account-Day Temporal Grid]
    MV --> ESV[Event Sequence View]
    MV --> RGV[Relational Graph View]
    MV --> SSV[Symbolic Semantic View]

    SEV --> N1[Static Precision Branch\nGBDT / Tabular Models]
    ATG --> N2[Temporal Behavior Branch\nSequence Modeling]
    ESV --> N2
    RGV --> N3[Relational Graph Branch\nGraph Intelligence / GNN]
    SSV --> SR[Symbolic Reasoning Layer\nHypothesis Validation + Role Inference + Consistency Checks + Red-Herring Checks]

    N1 --> FUSION[Neuro-Symbolic Fusion & Decision]
    N2 --> FUSION
    N3 --> FUSION
    SR --> FUSION
    DRIFT[Novelty & Drift Monitor] --> FUSION

    FUSION --> RISK[Mule Risk Score]
    FUSION --> WINDOW[Suspicious Interval]
    FUSION --> ROLE[Network Role / Behavioral Interpretation]
    FUSION --> CONF[Confidence & Rationale Bundle]

    RISK --> OPS[Investigator & Operations Layer\nCase Triage + Evidence Trail + Explanations + Workflow + Reporting]
    WINDOW --> OPS
    ROLE --> OPS
    CONF --> OPS

    OPS --> CL[Continual Learning & Evolution\nAnalyst Feedback + Ontology / Rule Updates + Model Retraining + Drift Monitoring]
    CL --> KCORE
```

### How to Read This Diagram

1. **Raw banking signals are first resolved into trusted canonical entities and events.**  
   This step reduces fragmentation and establishes a stable analytical foundation.

2. **A structured knowledge layer is built on top of the canonical foundation.**  
   Fraud ontology, knowledge graph structure, weak rules, and explanation templates provide semantic organization.

3. **The same ecosystem is represented through multiple aligned views.**  
   Static, temporal, event-sequence, relational, and symbolic representations are all derived from the same core reality.

4. **Neural and symbolic branches process complementary evidence.**  
   Neural branches detect hidden patterns. Symbolic reasoning validates context, roles, coherence, and fraud semantics.

5. **Fusion produces a richer decision than a single fraud score.**  
   The architecture aims to output not only risk, but also suspicious interval, interpretation, confidence, and rationale.

6. **The system supports investigators and evolves over time.**  
   Analyst feedback, ontology updates, model retraining, and drift monitoring allow the architecture to remain useful under changing fraud behavior.

---

## Architecture Diagram 2 — HYDRA-MuleNet (Implemented Evaluation Pipeline)

```mermaid
flowchart TB
    RAW[Raw Banking Data\nTransactions + Accounts + Customers + Metadata] --> INGEST[Data Ingestion & Canonicalization]
    INGEST --> CADL[Parquet / Source Data Loader]
    INGEST --> DUCK[DuckDB Analytical Engine]
    INGEST --> CAM[Canonical Account Model Builder]
    INGEST --> UAV[Unified Account View]

    UAV --> FE[Feature Engineering Layer]
    FE --> FS[Static Features\nDemographics / Metadata]
    FE --> FT[Temporal Features\nActivity, Bursts, Daily Aggregates]
    FE --> FB[Behavioral Fraud Signals\nStructuring / Pass-Through / Irregularities]
    FE --> FG[Graph & Network Features\nConnectivity / Topology / Concentration]

    FS --> SAFE[Safeguards & Validation]
    FT --> SAFE
    FB --> SAFE
    FG --> SAFE

    SAFE --> RH[Red-Herring Removal]
    SAFE --> AV[Adversarial Validation]
    SAFE --> NL[Label-Noise Handling / Confident Learning]
    SAFE --> GCV[Grouped Cross-Validation]

    RH --> ENS[Ensemble Training]
    AV --> ENS
    NL --> ENS
    GCV --> ENS

    ENS --> LGB[LightGBM Models]
    ENS --> CAT[CatBoost Model]
    ENS --> XGB[XGBoost Model]

    LGB --> FUSE[Risk Fusion & Calibration]
    CAT --> FUSE
    XGB --> FUSE

    FUSE --> SCORE[Final Mule Risk Score]
    SCORE --> TEMP[Temporal Localization\nSuspicious Window Decoding]

    TEMP --> OUT[Outputs\nSubmission / Reports / Audit Artifacts]
```

### What HYDRA-MuleNet Does

HYDRA-MuleNet is the **implemented, competition-tested realization** of the project.

Its job is to:
- convert fragmented banking tables into a stable account-centered analytical view,
- construct multiple feature families from that view,
- protect the pipeline against leakage and misleading shortcuts,
- combine multiple structured-data models,
- localize the likely suspicious time window for each risky account.

This makes the system more useful than a flat classifier because it supports the question:

> **Which account is risky, and during what period does the suspicious behavior likely occur?**

---

## End-to-End Solution Flow

The overall approach can be understood as the following connected process.

### 1. Problem Framing
We treated mule detection as a **dynamic behavioral problem**, not just a narrow binary task.

### 2. Data Understanding and Canonicalization
Fragmented source tables are integrated into a reliable **account-centered analytical representation**.

### 3. Multi-Family Feature Engineering
We engineer features across four key families:

- **Static features** — profile and metadata-level signals,
- **Temporal features** — activity rhythm, spikes, bursts, dormancy breaks,
- **Behavioral features** — structuring-style and suspicious transaction dynamics,
- **Graph/network features** — connectivity, concentration, pass-through, neighborhood risk.

### 4. Safeguards Against Shortcut Learning
We do not assume every predictive signal is trustworthy. The system explicitly addresses:

- red-herring features,
- leakage risk,
- train/test distribution shift,
- label noise,
- related-entity leakage across validation folds.

### 5. Ensemble Learning
Multiple boosted-tree learners are trained and fused so that complementary strengths can be combined under controlled validation.

### 6. Temporal Localization
After final risk scoring, a temporal localization stage identifies the **likely suspicious activity interval**.

### 7. Research Expansion Toward Neuro-Symbolic Fraud Intelligence
The implemented system is then positioned inside the broader NSFD-Mule direction, where the architecture can move toward:

- fraud semantics,
- graph-aware reasoning,
- explanation,
- concept drift response,
- continual knowledge evolution.

---

## Detailed Approach Summary

## 1. Canonical Data Foundation
A core design decision in this project is that **fraud intelligence is only as reliable as the analytical view it is built upon**.

Raw banking data is usually fragmented across multiple files, tables, entities, and views. Before modeling, the pipeline builds a canonical account-centered representation that standardizes and aligns these sources. This improves consistency and provides a trusted base for downstream feature engineering.

In the research architecture, this idea generalizes into broader **entity resolution and canonical event construction** across accounts, customers, counterparties, branches, channels, devices, IPs, and geography.

## 2. Multi-View Suspiciousness Modeling
Suspiciousness is not assumed to live inside one feature family.

Instead, the system studies accounts through multiple lenses:

- **static characteristics**,
- **activity rhythm over time**,
- **event-sequence behavior**,
- **transaction-network structure**,
- **semantic context and fraud roles**.

HYDRA-MuleNet approximates this through explicit feature engineering. NSFD-Mule generalizes it into a true multi-view neuro-symbolic representation layer.

## 3. Leakage-Aware Modeling Discipline
Fraud datasets often contain deceptively useful variables that do not represent true fraud behavior. The project therefore emphasizes **robustness over shortcut exploitation**.

This is handled through:

- **red-herring analysis and exclusion**,
- **adversarial validation** to detect distribution shift,
- **label-noise handling** through cross-model disagreement,
- **grouped validation** to prevent related-entity leakage,
- **safer fusion logic**.

This design choice is one of the strongest practical contributions of the work.

## 4. Ensemble-Based Risk Scoring
Instead of relying on one learner, the implemented pipeline uses a disciplined ensemble of gradient-boosting models. This allows the system to combine complementary strengths from different structured-data learners while preserving validation control.

The ensemble is fused into a final mule-risk score.

## 5. Suspicious Window Localization
A strong distinguishing aspect of the system is that it does not stop at account-level scoring. The pipeline also estimates the **time interval** during which suspicious behavior likely occurs.

This is operationally useful because investigation workflows often need:

- a risky entity,
- a likely suspicious phase,
- a narrower search space for analyst review.

## 6. Symbolic Reasoning as the Next Step
The research architecture expands beyond scoring into symbolic interpretation.

Its symbolic layer is intended to:

- validate suspicious behavior in context,
- infer roles and archetypes,
- attach semantic meaning to detected patterns,
- reduce over-reliance on unstable signals,
- provide structured explanations.

Importantly, the project positions this as a **soft knowledge layer**, not as a brittle hard-coded rule engine.

## 7. Continual Learning and Knowledge Evolution
Fraud behavior changes. A realistic architecture must account for **knowledge update lag**.

The proposed research direction therefore treats knowledge as **living structure**, not as frozen rules. In future development, this can be supported through:

- ontology refinement,
- knowledge graph updates,
- continual alignment between learned patterns and symbolic concepts,
- drift monitoring and retraining,
- analyst feedback loops.

---

## Key Findings from the Project

### 1. Mule suspiciousness is behavioral, not singular
No single attribute defines mule activity well. Suspiciousness appears through a combination of:
- activity rhythm,
- temporal irregularity,
- concentration patterns,
- connected structure.

### 2. Activity-based signals were especially strong
Features such as **Active Days** and **Active Span** emerged as highly informative indicators.

### 3. Temporal bursts matter
Mule behavior often becomes clearer through:
- spikes,
- bursts,
- dormancy breaks,
- structuring-style fragmentation.

### 4. Relational context adds value
Accounts look more suspicious when analyzed through their **network relationships**, not just in isolation.

### 5. Red-herring resistance is critical
Shortcut or administrative variables can create misleading performance. The final pipeline deliberately favored **behavioral evidence** over such fragile signals.

---

## Architecture Evolution

The project evolved through four major architecture stages.

| Stage | Architecture | Main Value | Main Limitation |
|---|---|---|---|
| **A1** | EA-Optimized Hybrid Mule Detection System | Established the multi-perspective idea across tabular, temporal, and graph views | Became tuning-heavy and difficult to validate cleanly |
| **A2** | Behavior-Specific / Knowledge-Guided Expansion | Improved interpretability through behavior modules, ontology ideas, and adaptive optimization | Too ambitious for stable competition implementation |
| **A3** | **HYDRA-MuleNet** | Strongest implemented system; clean validation, leakage control, ensemble learning, temporal localization | Rolled back explicit symbolic reasoning and broader adaptive optimization |
| **A4** | **NSFD-Mule** | Stronger long-term research architecture for explanation, reasoning, and adaptation | More complex to engineer, govern, and maintain |

This progression matters because it shows that the final project was not a random set of disconnected ideas. It was a **structured refinement process** that separated:

- what is **practical now**, from
- what is **promising next**.

---

## Base vs Implemented Architecture

| Component | NSFD-Mule (Base Research Architecture) | HYDRA-MuleNet (Implemented Architecture) |
|---|---|---|
| **Input Foundation** | Canonical entity-event foundation with broad entity resolution | Canonical account-centered analytical layer |
| **Representation** | Static, temporal, event-sequence, graph, and symbolic views | Static, temporal, behavioral, and graph/network features |
| **Pattern Learning** | Dedicated neural branches for tabular, temporal, relational, and novelty/drift modeling | Structured-data ensemble, mainly boosted-tree models |
| **Reasoning** | Explicit ontology, soft rules, semantic priors, contextual fraud reasoning | No full symbolic layer; some domain reasoning appears indirectly through safeguards and feature design |
| **Noise / Shortcut Handling** | Semantic consistency checks and knowledge-guided validation | Red-herring removal, adversarial validation, label-noise reduction, grouped CV |
| **Outputs** | Mule risk, suspicious interval, role/archetype, confidence, rationale bundle | Final mule-risk score plus suspicious activity window and reporting artifacts |

### Key Relationship
HYDRA-MuleNet should be understood as a **practical approximation** of the broader NSFD-Mule vision, not as a contradictory alternative.

---

## Results Snapshot

The implemented architecture, **HYDRA-MuleNet**, achieved strong official evaluation results.

| Metric | Public | Private |
|---|---:|---:|
| **AUC-ROC** | **0.999092** | **0.999480** |
| **F1-score** | **0.907475** | **0.934816** |
| **Temporal IoU** | **0.687079** | **0.699539** |
| **Temporal Windows Matched** | **949 / 960** | Official count not disclosed |
| **Leaderboard Position** | **8** | Private rank not disclosed |

### Interpretation
These results suggest that the system is strong along three important dimensions:

1. **Discrimination:** near-perfect ranking of mule vs legitimate accounts,  
2. **Decision quality:** strong balance between precision and recall,  
3. **Localization:** consistent identification of suspicious activity intervals.

A particularly encouraging observation is that the **private-set scores slightly exceeded the public-set scores**, which supports the claim that the model learned robust patterns rather than simply overfitting to the public leaderboard.

---

## Red-Herring Avoidance and Robustness

A major concern in fraud detection is that a model may perform well only because it relies on **shortcut variables** or dataset-specific artifacts.

This project explicitly tested and addressed that issue.

### Private Red-Herring Avoidance Scores

| Metric | Score |
|---|---:|
| RH_Avoidance_1 | 0.9845 |
| RH_Avoidance_2 | 0.9559 |
| RH_Avoidance_3 | 0.9661 |
| RH_Avoidance_4 | 0.9368 |
| RH_Avoidance_5 | 0.9466 |
| RH_Avoidance_6 | 1.0000 |
| RH_Avoidance_7 | 1.0000 |

### Why This Matters
These scores suggest that the final system relied primarily on **meaningful behavioral structure**, not on fragile or deceptive proxies. That strengthens the credibility of the performance and supports the broader research goal of building a detector that remains useful under shift.

---

## Strengths of the Overall Approach

### Practical strengths of HYDRA-MuleNet
- strong validation discipline,
- robust leakage control,
- multi-family suspiciousness modeling,
- effective ensemble fusion,
- suspicious-window localization,
- strong public and private evaluation performance.

### Research strengths of NSFD-Mule
- richer problem framing,
- explicit fraud knowledge representation,
- potential for explanation and role inference,
- better alignment with real-life evolving fraud behavior,
- stronger long-term adaptability.

---

## Known Limitations

### HYDRA-MuleNet limitations
- no full explicit symbolic reasoning layer,
- no direct ontology-backed behavior archetype reasoning,
- narrower than a full fraud-intelligence platform,
- built primarily as an offline evaluation pipeline.

### NSFD-Mule limitations / engineering challenges
- more complex to implement and validate,
- depends on stronger entity resolution,
- requires richer knowledge modeling and governance,
- symbolic knowledge can suffer from update lag if not maintained properly,
- needs a more mature operational stack than the competition pipeline.

These limitations are acknowledged openly in the project and are part of the reason the report clearly separates the implemented system from the research architecture.

---

## Why This Is Not Overengineering

The project argues that the broader architecture should not be dismissed as unnecessary complexity.

The problem itself is:
- dynamic,
- relational,
- noisy,
- partially deceptive,
- investigator-facing.

That means a richer architecture is justified when the goal extends beyond leaderboard scoring into real fraud intelligence.

At the same time, the project also recognizes the risk of complexity. That is why the final positioning is disciplined:

- **HYDRA-MuleNet** for reliable implementation and measurement,
- **NSFD-Mule** for the broader research and operational future.

---

## Repository Structure

```text
hydra_mulenet/
├── README.md               # Project documentation
├── requirements.txt        # Python dependencies
├── run_pipeline.py         # Main authoritative entrypoint (monolithic / robust)
├── run_hydra.py            # Modular entrypoint for advanced experimentation
├── run_hydra.sh            # Shell wrapper for one-click execution
├── core/                   # Central pipeline and orchestration logic
├── configs/                # YAML configuration files for different stages
├── data/                   # Data handling and schema definitions
│   └── raw/                # Place source data files here
├── features/               # Feature engineering (static, temporal, graph)
├── models/                 # Model architectures and branch definitions
├── evaluation/             # Metrics, validation strategies, and reporting
├── localization/           # Account-level activity window prediction
├── artifacts/              # Trained models, OOF predictions, and reports
│   └── models/static/      # Pre-trained model weights (.pkl)
├── logs/                   # Execution logs
└── experiments/            # Previous iterations and experimental scripts
```

---

## Getting Started

## 1. Environment Setup
The project requires **Python 3.10+**.

```bash
python -m venv .venv
source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

For development and the optional graph/deep-learning branches, use the pinned
project extras instead:

```bash
pip install -e '.[dev,graph,boosters,deep-learning]'
pytest
```

## 2. Data Preparation
Place the required competition data inside `data/raw/`.

Expected inputs include:
- `train_labels.parquet`
- transaction data under `data/raw/transactions/`
- account metadata and other source files, if applicable.

> Dataset files are not included in the repository.

## 3. Running the Pipeline
Run the main robust pipeline:

```bash
python run_pipeline.py
```

The supported, modular entrypoint is:

```bash
python run_hydra.py --config configs/default.yaml --no-resume
```

Or use the modular shell wrapper:

```bash
./run_hydra.sh
```

---

## Model Assets

Pre-trained model weights are expected in:

```text
artifacts/models/static/
```

These support reproducibility and direct inference workflows where appropriate.

---

## File Type and Repository Compliance

### Allowed file types
- `.py`
- `.ipynb`
- `.sh`
- `.json`
- `.yaml`
- `.txt`
- `.md`
- `.pkl`
- `.pt`

### Repository policy
- no raw datasets are stored in the repository,
- source logic remains preserved in `core/` and `features/`,
- historical work is archived in `experiments/`,
- architecture and analysis documents can be maintained separately for auditability.

---

## Suggested Reading Order

For someone opening the repository for the first time, the best order is:

1. **Read this README** for the complete project picture.  
2. Review the **implemented HYDRA-MuleNet pipeline** and repository structure.  
3. Study the **NSFD-Mule architecture diagram** to understand the broader research thesis.  
4. Examine the **feature engineering, safeguards, ensemble, and temporal localization logic**.  
5. Compare the **implemented architecture** with the **base research architecture** to understand both the current system and the future direction.

---

## Final Takeaway

This project should be understood at two levels.

### What has been achieved in practice
**HYDRA-MuleNet** shows that a leakage-aware, feature-rich, multi-stage AML pipeline can produce:
- very strong mule-account ranking,
- strong classification balance,
- reliable suspicious-window localization,
- high resistance to red-herring shortcuts.

### What the research argues for next
**NSFD-Mule** argues that real mule hunting ultimately requires more than classification. It requires:
- multi-view behavioral intelligence,
- graph-aware reasoning,
- structured fraud knowledge,
- explanation support,
- adaptability under evolving fraud behavior.

In that sense, this project is both:

- a **working, validated competition system**, and
- a **serious neuro-symbolic fraud-intelligence direction** for the future of mule-account detection.

---

## Citation / Project Context

This README is a repository-ready synthesis of the project report and architecture positioning for **Team Parachute’s MuleHunter submission**, combining:
- executive summary,
- problem framing,
- implemented pipeline design,
- target neuro-symbolic architecture,
- experimental evolution,
- results,
- red-herring robustness,
- future research direction.
