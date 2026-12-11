# Windows Environment Commands

This directory contains the virtual environment's Windows executables and command wrappers. `python.exe` runs the isolated interpreter, while `pip.exe`, `jupyter.exe`, and related launchers are installed entry points for the environment's packages.

Use the interpreter explicitly from the repository root, for example:

```powershell
.venv\Scripts\python.exe -m src.ml.clv_engine
```

The executable files are generated and ignored; this README explains their role without versioning binaries.
