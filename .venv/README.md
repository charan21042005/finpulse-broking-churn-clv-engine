<div align="center">

<p align="center"><img src="../assets/banner.svg" alt="FinPulse AI" width="100%" /></p>

# 🐍 FinPulse AI · Local Python Environment

<p>
  <img src="https://img.shields.io/badge/Environment-Python_Virtualenv-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python virtual environment" />
  <img src="https://img.shields.io/badge/Platform-Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white" alt="Windows environment" />
  <img src="https://img.shields.io/badge/Dependencies-requirements.txt-16A34A?style=for-the-badge&logo=pypi&logoColor=white" alt="Dependencies from requirements file" />
  <img src="https://img.shields.io/badge/Runtime-Local_Only-64748B?style=for-the-badge&logo=git&logoColor=white" alt="Local generated runtime" />
</p>

</div>

---

This directory is the local virtual environment used to run the project. It contains an isolated Python interpreter, installed third-party packages, command launchers, and Jupyter support files. The environment is generated locally and is **not** the source of truth for dependencies; `requirements.txt` is the versioned dependency list.

## Rebuild it

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The active local environment at the time this guide was written reports Python 3.10.11, while the project setup asks for Python 3.11 or newer. Use Python 3.11+ for a clean reproduction of the documented project configuration.

## Directory guides

- [Include](./Include/README.md) — native extension header location.
- [ipython](./ipython/README.md) — local IPython profiles and interactive state.
- [Lib](./Lib/README.md) — Python standard library and installed packages.
- [Scripts](./Scripts/README.md) — Windows interpreter and installed command entry points.
- [share](./share/README.md) — shared resources such as the Jupyter kernel specification.

These guides describe the environment folders only. Do not edit dependency source here as a project change; update project code or dependency declarations and recreate the environment instead.

---

<div align="center"><img src="../assets/footer.svg" alt="FinPulse AI footer" width="100%" /></div>
