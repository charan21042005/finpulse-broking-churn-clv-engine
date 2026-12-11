<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🧪 FinPulse AI Validation Suite

<p>
  <img src="https://img.shields.io/badge/Runner-Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="Pytest" />
  <img src="https://img.shields.io/badge/Focus-SQL_%2B_ML_%2B_API-7C3AED?style=flat-square" alt="SQL ML API" />
  <img src="https://img.shields.io/badge/Coverage_Target-85%25-0891B2?style=flat-square" alt="Coverage target" />
</p>

---

</div>

## 📌 Purpose

This folder will validate schema integrity, point-in-time correctness, model quality, explanation contracts, and API behavior. Tests are planned alongside implementation; no test suite has been added yet.

## ✅ Planned Verification Areas

| Area | Assertions |
| :--- | :--- |
| SQL integrity | Four tables exist, keys link correctly, row-level domain rules hold |
| Temporal leakage | Feature maximum timestamp is at or before T0; labels use the forward window |
| Feature pipeline | Expected feature names, null policy, and RFM quintile bounds |
| Model evaluation | Report PR-AUC, Recall@Top-20%, and Brier score on held-out time cohort |
| API contracts | Response schemas, valid/unknown client behavior, and latency measurement |
| Explainability | Top positive/protective drivers and SHAP additive consistency |

## ▶️ Running Checks

When the suite is implemented, run it from the repository root with:

```bash
python -m pytest -v
```

Record actual measured metrics in generated reports; keep specification targets clearly labeled as targets.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
