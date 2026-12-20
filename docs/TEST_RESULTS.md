# Release candidate validation

The tests and offline demonstration ran on Windows Python 3.11 and WSL Ubuntu Python 3.13.18. Both code test suites passed 24 of 24 tests. The package was built and installed into an isolated workspace target from its own pyproject.toml, and the demo ran from outside the source directory on WSL.

| Offline demo result | Windows source | WSL installed |
|---|---:|---:|
| Baseline comparators | 15 | 15 |
| Verified candidate comparators | 12 | 12 |
| Distinct candidate programs | 140 | 140 |
| Binary input errors | 0 of 64 | 0 of 64 |
| Held-out permutation errors | 0 of 720 | 0 of 720 |
| Incorrect candidate rejected with witness | Yes | Yes |
| Stop, checkpoint and resume | Passed | Passed |
| Rollback restored predecessor | Yes | Yes |
| Hosted calls | 0 | 0 |
| Additional spending | $0 | $0 |

The concrete failed proposal was an empty sorting network and the returned counterexample was [0,0,0,0,1,0]. Correctness of the improved candidate is independently checked by exhaustive binary vectors under the zero-one principle, with the permutation suite as a separate regression. This measures comparator operations, without a claim about speed or general model capability.

The public CI workflow is provided for future GitHub execution. No public workflow has run. Local model tests used fixtures and simulated server responses. No model was downloaded or invoked during public staging.
