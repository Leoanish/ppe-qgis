"""Run every test, then leave at once with the tests' result. QGIS can crash while it shuts down after the last test
(a known teardown problem of the QGIS test app, seen with 'double free' or a segmentation fault after "OK"), which
would mark passing tests as failed; os._exit skips that shutdown."""
import os
import sys
import unittest

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.dirname(here))
result = unittest.TextTestRunner(verbosity=int(os.environ.get("PPE_TEST_VERBOSITY", "2"))).run(
    unittest.defaultTestLoader.discover(here)
)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0 if result.wasSuccessful() else 1)
