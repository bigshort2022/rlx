import subprocess
import sys
import unittest
from pathlib import Path


class LazyPackageImportTest(unittest.TestCase):
    def test_package_import_does_not_require_numerical_runtime(self):
        result = subprocess.run(
            [sys.executable, '-c', '''
import importlib.abc
import sys
class BlockNumerical(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mlx', 'torch', 'numpy', 'gymnasium'}:
            raise AssertionError('unexpected numerical import: ' + fullname)
sys.meta_path.insert(0, BlockNumerical())
import rlx
assert 'PPO' in dir(rlx)
assert 'rlx.algorithms' not in sys.modules
try:
    rlx.not_an_algorithm
except AttributeError:
    pass
else:
    raise AssertionError('unknown export accepted')
'''],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_algorithm_export_resolves_and_caches(self):
        result = subprocess.run(
            [sys.executable, '-c', '''
import sys
import types
import rlx
algorithms = types.ModuleType('rlx.algorithms')
expected = object()
algorithms.PPO = expected
sys.modules['rlx.algorithms'] = algorithms
from rlx import PPO
assert PPO is expected
assert rlx.__dict__['PPO'] is expected
'''],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
