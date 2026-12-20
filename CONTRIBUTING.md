# Contributing

Use Python 3.11 or later and an isolated virtual environment. Open a focused issue or pull request describing the reproducible problem, intended behavior and verification method. Run:

```sh
python -m unittest discover -s tests -v
orchestra --state contribution-demo-state demo
```

Provide synthetic or licensed fixtures. Keep model data, personal files, logs, secrets and private research outside the repository. Compare candidates with independently checked baselines and record seeds, configuration and correctness evidence.

Worker registration, program interpretation, verification and resource limits require especially careful review. Contributions must retain the restriction against arbitrary model-generated code execution. Keep generated candidate genomes separate from the trusted policy and evaluator. New providers must be explicitly enabled, authorized, budgeted and tested using mocked responses.

Code is made available under Apache-2.0. By contributing, ensure you have the rights to provide your work under that license and include any required notices.
