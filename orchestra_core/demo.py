"""Reproducible local demonstration using the public comparator problem."""
from dataclasses import asdict
import json
from pathlib import Path

from .cli import make_registry
from .controller import Controller, Task
from .promotion import Promotion
from .resources import Limits
from .store import Store


def run_demo(store, state):
    if (state / "STOP").exists():
        raise InterruptedError("Clear the emergency stop before starting")
    limits = Limits(seconds=45, model_calls=0, cpu_workers=1,
                    population=12, generations=12, ram_reserve=1024**3)
    project = store.project("demo", "Improve and independently verify a six-input comparator network")
    run = store.run(project, {"kind": "demo", "limits": asdict(limits), "seed": 1729})
    tasks = [Task("arithmetic", "exact-rational", "Check rational arithmetic",
                  {"a": "17/23", "b": "5/7", "op": "*"}),
             Task("optimization", "evolution", "Find a verified sorting network",
                  {"problem": "sort-network-6", "seed": 1729},
                  dependencies=("arithmetic",), seconds=limits.seconds)]
    controller = Controller(store, run, make_registry(store, run, limits), state, limits)
    controller.add(tasks)
    # Demonstrate a real STOP boundary, snapshot, and reopening the database.
    marker = state / "STOP"
    with marker.open("x"):
        pass
    try:
        paused = controller.execute()
        if paused != "paused":
            raise RuntimeError("Pause checkpoint did not take effect")
        checkpoint = state / (run + ".checkpoint.sqlite3")
        store.checkpoint(checkpoint)
    finally:
        marker.unlink(missing_ok=True)
    with_store = Store(store.path)
    try:
        resumed = Controller(with_store, run, make_registry(with_store, run, limits), state, limits)
        resumed.add(tasks)
        status = resumed.execute()
        if status != "completed":
            raise RuntimeError("Demo interrupted. Its state is preserved; use a new demo state for another scripted run")
        result = json.loads(next(row["result"] for row in resumed.status()
                                 if row["id"] == "optimization"))
        promotion = Promotion(with_store, project)
        before = promotion.active()
        rejected = promotion.promote([], run)
        if rejected["accepted"] or rejected["proof"]["counterexample"] is None:
            raise RuntimeError("Counterexample gate did not reject an incorrect program")
        with_store.remember(project, "failure", json.dumps(rejected["proof"]["counterexample"]),
                            json.dumps({"run": run, "candidate": rejected["candidate"]}), tags=("sorting", "counterexample"),
                            verified=True, exact=True)
        accepted = promotion.promote(result["winner"]["code"], run)
        if not accepted["accepted"]:
            raise RuntimeError("No strict improvement over active demo version; use a new demo state")
        rollback = promotion.rollback(run)
        if rollback["id"] != before["id"]:
            raise RuntimeError("Rollback identity mismatch")
        report = {"run_id": run, "status": status, "paused": paused,
                  "checkpoint": checkpoint.name, "baseline_operations": before["proof"]["operations"],
                  "candidate_operations": accepted["proof"]["operations"],
                  "candidate_proof": accepted["proof"], "counterexample": rejected["proof"]["counterexample"],
                  "unique_programs": result["unique_programs"], "rollback_restored": True,
                  "spending_usd": 0, "hosted_calls": 0, "integrity": with_store.integrity()}
        (state / (run + ".json")).write_text(json.dumps(report, indent=2), encoding="utf8")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        with_store.close()
