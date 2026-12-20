# Orchestra

Orchestra is a local-first Python framework for reproducible AI-assisted research. It decomposes work into typed tasks, records hypotheses and candidate lineage in SQLite, schedules trusted computational workers, and evaluates candidates before accepting them. It also experiments with prompts, model selection and multi-agent collaboration using objective benchmarks.

**Version 1.0 RC1** is a standalone release candidate. Core deterministic workflows and portable jobs run without any model or paid service. Optional local Ollama experiments discover already installed models and require a reviewed model digest list.

## Install and try it

Python 3.11 or later is required. From an extracted source release or clone:

```sh
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell), then run:

```sh
python -m pip install .
orchestra --state demo-state demo
```

The demo decomposes a small problem, checkpoints with STOP, reopens the persisted run, evolves a six-input sorting network, and independently checks correctness. It rejects an incorrect candidate with a counterexample, promotes a verified lower-operation candidate, and rolls back to the previous program. Use a fresh state for the scripted demonstration. To run directly from source without packaging, replace `orchestra` with `python -m orchestra_core`.

Measured on the release-development Windows host with Python 3.11, the demo evaluated 140 unique programs and improved a 15-comparator baseline to a 12-comparator candidate. The winner passed every binary vector and 720 distinct input permutations. The rollback restored the original version. There were zero hosted calls and zero additional API spending. Operation count is an algorithm metric, and wall-clock speedup has not been established.

## Architecture

```mermaid
flowchart TD
    U[CLI and campaign profiles] --> C[Persistent task controller]
    C --> D[Registered deterministic workers]
    C --> O[Optional admitted local model routing]
    O --> A[Bounded agent and prompt evolution]
    D --> V[Independent verification]
    A --> V
    V --> S[(SQLite memory and lineage)]
    S --> C
    D --> P[Restricted algorithm promotion]
    P --> S
    C --> W[Portable job packages]
```

Adaptive orchestration explores models, agent roles, collaboration graphs, prompt and context strategies while accounting for measured correctness, time and tokens. The scheduler enforces task dependencies, finite budgets and resource reserves. A failed candidate remains useful evidence for later research. Models produce structured text, and only reviewed worker interfaces can execute computations.

The controlled self-improvement example evolves a closed comparator representation. A separate evaluator applies exhaustive verification and held-out cases before a transaction changes the active algorithm pointer. Prior versions stay available for rollback. Research may extend the closed program grammars through ordinary reviewed contributions.

## Campaigns and benchmarks

```sh
orchestra --state research-state run --project benchmark --profile quick
orchestra --state research-state status
orchestra --state research-state checkpoint research-backup.sqlite3
orchestra --state research-state run --project algorithms --profile quick
orchestra --state research-state autonomous --profile quick --rounds 5
```

Use `pause` from another terminal and `clear-pause` followed by `resume RUN_ID` to recover a normal campaign. Use `report RUN_ID` for its saved JSON. The generated benchmark tests 81 deterministic cases in nine categories, with separate train, validation and held-out groups for model experiments. Run the automated tests with `python -m unittest discover -s tests -v`.

## Optional local inference

With an existing locally configured Ollama service:

```sh
orchestra models
```

Review the installed model's provenance and digest. Copy `examples/admission.example.json` to `admission.local.json`, replace its placeholder with the reviewed exact digest, and select a model that fits the hardware.

```sh
orchestra --state model-state model-benchmark --model gpt-oss:20b --admission admission.local.json --config examples/desktop-limits.json --strategy resource
```

GPT-OSS 20B is a configuration example. Its fit and accuracy have not been measured in this release. Smaller installed models may be appropriate, especially when VRAM is limited. Repeat `--model` for multiple admitted models. The `collective` command evolves restricted agent DAGs. Local routing uses one request at a time, and the controller rejects changed digests. Hosted adapter support is planned. The runtime interface makes it possible to add explicit opt-in adapters with reviewed budgets.

## Documentation

- [Capability matrix](docs/CAPABILITIES.md)
- [Architecture and extension guide](docs/ARCHITECTURE.md)
- [Model and hardware compatibility](docs/MODELS.md)
- [Security boundaries](SECURITY.md)
- [Contributing](CONTRIBUTING.md)
- [Roadmap](ROADMAP.md)
- [License](LICENSE)

The project is intended for developers, students and research engineers who want inspectable local workflows, reproducible algorithm experiments and bounded model evaluation. Contributors can help expand trusted domain interfaces, add independent evaluators and harden portable workers. See the capability matrix for experimental and planned items.
