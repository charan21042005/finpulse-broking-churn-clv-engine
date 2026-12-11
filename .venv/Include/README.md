# Native Extension Headers

Python packages that compile native extensions may place development headers under this directory. The compiler uses headers to connect C/C++ extension code with the Python runtime and its binary interfaces.

This project does not store its application source here. The directory may be empty until a package requiring native compilation is installed. It is generated as part of the local virtual environment.
