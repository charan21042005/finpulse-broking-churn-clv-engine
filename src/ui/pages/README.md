<div align="center">

<p align="center"><img src="../../../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# FinPulse AI Portal Pages

<p>
  <img src="https://img.shields.io/badge/Pages-2_Workflows-2563EB?style=flat-square" alt="Two views" />
  <img src="https://img.shields.io/badge/Charts-Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Days_10_11-Pages_Built-16A34A?style=flat-square&logo=checkmarx&logoColor=white" alt="Days 10 and 11 pages built" />
</p>

---

</div>

## Page index

| Page | User task | Status and content |
| :--- | :--- | :--- |
| [`1_Executive_Retention.py`](./1_Executive_Retention.py) | Review portfolio retention patterns | Built: API-backed metrics, channel/persona filters, cohort outcome heatmap, persona and channel summaries |
| [`2_Client_Risk_Inspector.py`](./2_Client_Risk_Inspector.py) | Inspect and simulate one client | Built: bounded ID search, calibrated risk/value cards, soft persona bars, additive SHAP waterfall, saved action, budget/uplift scenarios |

## Interaction contract

Filters are sent as API query parameters. Show INR and percentages with their definitions, preserve empty/error states, and do not hard-code portfolio values. Current-month activity is defined by the prepared trade count. Cohort outcomes refer to one forward inactivity-label window, not confirmed account closure.

---

<div align="center"><img src="../../../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
