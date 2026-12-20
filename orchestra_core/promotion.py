"""Transactional promotion and rollback of one restricted algorithm family."""
import json
from itertools import product, permutations

from .evolve import SortNetwork
from .store import canonical, identity


def evaluate(code):
    problem = SortNetwork()
    if not problem.validate(code):
        raise ValueError("Malformed comparator program")
    exact = problem.evaluate(code)
    witness = next((list(row) for row in product((0, 1), repeat=6)
                    if problem.execute(code, row) != sorted(row)), None)
    held_out = sum(problem.execute(code, row) != sorted(row)
                   for row in permutations(range(6)))
    return {**exact, "counterexample": witness, "held_out_errors": held_out,
            "held_out_cases": 720}


class Promotion:
    """Only comparator genomes can change. Evaluator, policies and code stay fixed."""
    def __init__(self, store, project):
        self.store, self.project = store, project
        self.db = store.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS algorithm_versions(
                project TEXT, id TEXT, code TEXT, proof TEXT, predecessor TEXT,
                PRIMARY KEY(project,id));
            CREATE TABLE IF NOT EXISTS algorithm_pointer(project TEXT PRIMARY KEY, active TEXT);
        """)
        baseline = SortNetwork().initial()
        key = identity(baseline)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO algorithm_versions VALUES(?,?,?,?,NULL)",
                            (project, key, canonical(baseline), canonical(evaluate(baseline))))
            self.db.execute("INSERT OR IGNORE INTO algorithm_pointer VALUES(?,?)", (project, key))

    def active(self):
        row = self.db.execute("SELECT v.* FROM algorithm_versions v JOIN algorithm_pointer a "
                              "ON v.project=a.project AND v.id=a.active WHERE v.project=?",
                              (self.project,)).fetchone()
        if row is None:
            raise ValueError("Invalid active version")
        code = json.loads(row["code"])
        if identity(code) != row["id"] or evaluate(code) != json.loads(row["proof"]):
            raise ValueError("Active version failed replay")
        return {"id": row["id"], "code": code, "proof": json.loads(row["proof"]),
                "predecessor": row["predecessor"]}

    def promote(self, code, run):
        before = self.active()
        proof = evaluate(code)
        accepted = (proof["verified"] and proof["held_out_errors"] == 0
                    and proof["operations"] < before["proof"]["operations"])
        key = identity(code)
        with self.db:
            if accepted:
                self.db.execute("INSERT OR IGNORE INTO algorithm_versions VALUES(?,?,?,?,?)",
                                (self.project, key, canonical(code), canonical(proof), before["id"]))
                self.db.execute("UPDATE algorithm_pointer SET active=? WHERE project=? AND active=?",
                                (key, self.project, before["id"]))
            self.db.execute("INSERT INTO events(run,at,kind,payload) VALUES(?,strftime('%s','now'),?,?)",
                            (run, "algorithm-promotion", canonical({"candidate": key, "accepted": accepted, "proof": proof})))
        return {"candidate": key, "accepted": accepted, "proof": proof}

    def rollback(self, run):
        before = self.active()
        predecessor = before["predecessor"]
        if predecessor is None:
            raise ValueError("No predecessor")
        row = self.db.execute("SELECT code,proof FROM algorithm_versions WHERE project=? AND id=?",
                              (self.project, predecessor)).fetchone()
        if row is None or identity(json.loads(row["code"])) != predecessor or evaluate(json.loads(row["code"])) != json.loads(row["proof"]):
            raise ValueError("Predecessor failed replay")
        with self.db:
            self.db.execute("UPDATE algorithm_pointer SET active=? WHERE project=? AND active=?",
                            (predecessor, self.project, before["id"]))
            self.db.execute("INSERT INTO events(run,at,kind,payload) VALUES(?,strftime('%s','now'),?,?)",
                            (run, "algorithm-rollback", canonical({"from": before["id"], "to": predecessor})))
        return self.active()
