# Architecture and extension guide

The CLI chooses a bounded profile and creates a content-addressed run record in SQLite. Controller tasks declare a worker, input schema, explicit dependencies, resource estimates and a registered independent verifier. Workers run under cooperative checks. The controller commits verified results or retries bounded failures, and restores a running task to pending on resume.

The Store contains project-scoped facts, constraints, hypotheses, counterexamples, trial lineage, and audit events. Exact verified constraints are always included in context packets within their configured budget. HybridMemory adds chunk and embedding retrieval scoped to the project. Model output is evidence and must pass schema and verification checks before being used.

Evolution is defined in orchestra_core/evolve.py. A new domain should provide initial, validate, evaluate, mutate, crossover, behavior and render methods. The evaluator defines correctness independently of mutation, and only verified candidates are eligible as final winners. Render emits a readable representation; the framework evaluates closed programs through the trusted interpreter. Register a new Task worker with Controller.Registry and supply a distinct checker.

For controlled promotion, orchestra_core/promotion.py implements a deliberately restricted comparator program version table and active pointer. It revalidates the active and predecessor identities. The demo combines a task DAG, STOP, SQLite backup, resuming the task graph, evolutionary generation, all-input proof, held-out verification, counterexample rejection and rollback. It is a scripted exercise; use a new state for a repeat. Normal run and autonomous sessions support explicit resume.

The public portable interface accepts only fixed benchmark and evolution jobs:

```sh
python -m orchestra_core.portable create --kind evolution --problem sort-network-6 --output job.zip
python -m orchestra_core.portable run --job job.zip --state worker-state --output result.zip
python -m orchestra_core.portable verify --result result.zip
python -m orchestra_core.portable import --result result.zip --archive result-archive --state desktop-state
```

Transfer archives manually. The local lease queue supports capabilities, expiry, heartbeats and reclaim. A publicly exposed distributed service is outside this release.
