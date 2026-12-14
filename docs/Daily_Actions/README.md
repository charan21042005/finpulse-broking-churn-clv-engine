<div align="center">

<!-- FinPulse AI documentation banner -->
<p align="center">
  <img src="../../assets/banner.svg" alt="FinPulse AI" width="100%" />
</p>

# 📚 FinPulse AI · Daily Build Actions
### Day-by-Day Concepts, Implementation Notes, Commands & Verification Gates

<p align="center">
  <img src="https://img.shields.io/badge/Build_Plan-12_Days-0284C7?style=flat-square&logo=gitbook&logoColor=white" alt="12 day build plan" />
  <img src="https://img.shields.io/badge/Sprints-4-7C3AED?style=flat-square&logo=target&logoColor=white" alt="Four sprints" />
  <img src="https://img.shields.io/badge/Daily_Logs-Write_As_Built-0891B2?style=flat-square&logo=readthedocs&logoColor=white" alt="Daily logs written as built" />
  <img src="https://img.shields.io/badge/Focus-Python_%2B_SQL_%2B_ML-16A34A?style=flat-square&logo=python&logoColor=white" alt="Python SQL and ML" />
</p>

---

</div>

## 📌 Purpose

This folder is FinPulse AI’s day-by-day engineering journal. It will record what we learn and build as the project advances through the 12-day roadmap. Each entry should help a reader understand the concept, reproduce the work, and verify the result.

Daily logs will be drafted alongside each build day. This index and the sprint guides establish the structure; they do not claim that future implementation or verification work is complete.

## 🧭 How to Use This Journal

1. Start with the relevant sprint guide and the matching day in the [12-Day Roadmap](../FinPulse_AI_12Day_Build_Roadmap.docx).
2. Create a `Day_XX_Action_Log.md` when implementation for that day begins.
3. Explain ideas from first principles, then connect them to the code, SQL, model, or UI built that day.
4. Record commands with their working directory, shell, prerequisites, and expected result. Mark a command as verified only after it has been run successfully.
5. Record actual outputs and metrics. Keep targets from the [SRS](../FinPulse_AI_Broking_Churn_CLV_SRS.docx) labeled as targets until measured.
6. Add useful, repeatable commands to that sprint’s `COMMANDS_RUNBOOK.md` as the build progresses.

## 🗂️ Sprint Vaults

| Sprint | Days | Focus | Guide | Status |
| :---: | :---: | :--- | :--- | :---: |
| **1 · Data & SQL** | 01–03 | Repository foundation, synthetic broking records, DuckDB features | [Sprint 1 guide](./Sprint_1_Data_and_SQL/README.md) | Days 1–3 complete |
| **2 · Churn, CLV & Personas** | 04–06 | Temporal model benchmark, calibration, brokerage CLV, GMM | [Sprint 2 guide](./Sprint_2_Churn_CLV_and_Personas/README.md) | Days 4–6 built; BIC caveat documented |
| **3 · Explainability & API** | 07–09 | SHAP, Next-Best-Action, FastAPI contracts | [Sprint 3 guide](./Sprint_3_Explainability_and_API/README.md) | Days 7–9 complete |
| **4 · UI & Delivery** | 10–12 | Executive and RM portal, quality suite, reproducible delivery | [Sprint 4 guide](./Sprint_4_Dashboard_and_Delivery/README.md) | Days 10–12 implemented; model benchmark gates documented honestly |

## 📝 Daily Log Format

Each daily action log should use a consistent, reviewable structure:

| Section | What to capture |
| :--- | :--- |
| **Objective & outcome** | The day’s deliverable and its actual completion state |
| **Why this matters** | The broking business problem and engineering context |
| **Concept cards** | First-principles explanation, terminology, and a small example |
| **Build map** | Files and components created or changed, with their responsibilities |
| **Implementation walkthrough** | Key code, SQL, design choices, and trade-offs in plain language |
| **Commands & runbook** | Copy-paste commands, shell, working directory, expected and observed output |
| **Verification gate** | Checks run, evidence, measured results, and remaining gaps |
| **Troubleshooting notes** | Errors encountered and the fix that resolved them |
| **Spaced recall** | Short questions to revisit concepts from earlier days |
| **Interview defense** | Likely questions and concise, evidence-based answers |
| **Next build** | Dependencies and handoff to the next day |

## 🧱 Planned Directory Layout

```text
docs/Daily_Actions/
├── README.md
├── Sprint_1_Data_and_SQL/
│   ├── README.md
│   ├── Day_01_Action_Log.md
│   ├── Day_02_Action_Log.md
│   ├── Day_03_Action_Log.md
│   └── COMMANDS_RUNBOOK.md
├── Sprint_2_Churn_CLV_and_Personas/
│   ├── README.md
│   ├── Day_04_Action_Log.md
│   ├── Day_05_Action_Log.md
│   ├── Day_06_Action_Log.md
│   └── COMMANDS_RUNBOOK.md
├── Sprint_3_Explainability_and_API/
│   ├── README.md
│   ├── Day_07_Action_Log.md
│   ├── Day_08_Action_Log.md
│   ├── Day_09_Action_Log.md
│   └── COMMANDS_RUNBOOK.md
└── Sprint_4_Dashboard_and_Delivery/
    ├── README.md
    └── Day_10_Action_Log.md
```

Sprint 2 contains detailed Day 4, Day 5, and Day 6 learning logs plus a command runbook. Day 5's held-out Brier score is 0.1365 after isotonic calibration. Day 6 assigns four probabilistic personas to 15,000 clients; its silhouette reference passed, while BIC prefers more than four components. The action logs retain formulas, assumptions, verification, and limitations.

## 📖 Source Blueprints

- [FinPulse AI SRS](../FinPulse_AI_Broking_Churn_CLV_SRS.docx) — requirements, schema, business metrics, and temporal contract.
- [FinPulse AI 12-Day Roadmap](../FinPulse_AI_12Day_Build_Roadmap.docx) — day objectives, labs, verification gates, and deliverables.
- [Project README](../../README.md) — architecture, repository map, and local setup.

---

<div align="center">
  <img src="../../assets/footer.svg" alt="FinPulse AI footer" width="100%" />
</div>
