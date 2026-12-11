# FinPulse AI Local Python Environment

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
