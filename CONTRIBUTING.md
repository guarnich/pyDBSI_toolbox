# Contributing to pyDBSI

Thank you for your interest in pyDBSI. Questions, bug reports and contributions are welcome.

## Getting help

Open an issue on the [GitHub issue tracker](https://github.com/guarnich/pyDBSI_toolbox/issues)
and label it as a question. Please include the toolbox version (`dbsi_toolbox.__version__`, also
written in every `run_report.txt`), your operating system and Python version, and a short
description of the acquisition protocol (b-values, number of directions).

## Reporting a bug

Open an issue with:

- what you ran (the command line, or the Python call) and the full error message;
- the `run_report.txt` written next to the output maps, if the fit completed;
- if possible, a minimal example that reproduces the problem, for instance a few voxels saved
  with their b-values and b-vectors. Please do not upload data that could identify a person.

## Suggesting a change or a new feature

Open an issue first describing the problem the change solves. Changes to the model or its
defaults alter the output maps, so they are discussed before any code is written: please say
what you expect the change to do to the estimates and how it could be measured.

## Contributing code

1. Fork the repository and create a branch from `main`.
2. Install the package in editable mode with the test dependencies:
   ```bash
   pip install -e .
   pip install pytest
   ```
3. Make your change. Every change to the fit must come with a test in `tests/` that fails
   without it; tests use synthetic voxels with known ground truth where possible.
4. Run the whole suite and check that it passes:
   ```bash
   pytest tests
   ```
5. If the change alters the output maps, say so in the pull request and update the version in
   `dbsi_toolbox/__init__.py` (the single source of the version) and the README.
6. Open a pull request against `main` describing what changed and why.

The test suite runs automatically on every push and pull request.

## Code of conduct

Be respectful and constructive in issues, pull requests and discussions. Harassment or
discriminatory language will not be tolerated.
