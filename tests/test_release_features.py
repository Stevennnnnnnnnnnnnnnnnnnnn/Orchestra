import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from orchestra_core.admission import AdmittedRuntime
from orchestra_core.inference import ModelFailure, OllamaRuntime
from orchestra_core.evolve import SortNetwork
from orchestra_core.promotion import Promotion
from orchestra_core.store import Store


class ReleaseFeatures(unittest.TestCase):
    def test_digest_changed_and_unknown(self):
        runtime = AdmittedRuntime("http://127.0.0.1:11434", {"example:latest": "a"*64})
        with patch.object(OllamaRuntime, "request", return_value={"models": [
                {"name": "example:latest", "digest": "b"*64}]}):
            with self.assertRaises(ModelFailure):
                runtime.chat("example:latest", [], 1024, 32, 10, 1)
            with self.assertRaises(ModelFailure):
                runtime.chat("unadmitted", [], 1024, 32, 10, 1)
            with self.assertRaises(ModelFailure):
                runtime.request("/api/pull", {"model": "example:latest"})

    def test_promotion_and_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / "test.sqlite3")
            try:
                project = store.project("test", "Restricted comparator optimization")
                run = store.run(project, {})
                control = Promotion(store, project)
                before = control.active()
                self.assertFalse(control.promote([], run)["accepted"])
                winner = SortNetwork().construct(lambda: None)
                self.assertTrue(control.promote(winner, run)["accepted"])
                self.assertEqual(control.rollback(run)["id"], before["id"])
            finally:
                store.close()
