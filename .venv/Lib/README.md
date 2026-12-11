# Python Libraries and Installed Packages

On Windows, `Lib` contains the Python standard library and usually a `site-packages` directory with packages installed into this virtual environment, including NumPy, pandas, DuckDB, scikit-learn, XGBoost, and notebook tooling.

These are third-party/runtime files, not FinPulse application code. They are intentionally ignored by Git. Record dependency requirements in the project-level `requirements.txt`; do not add a README to every vendor package or edit installed package files to change project behavior.
