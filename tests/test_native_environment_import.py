import subprocess
import sys
import unittest


class NativeEnvironmentImportTest(unittest.TestCase):
    def test_cartpole_works_without_envpool(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.modules['envpool'] = None; "
                "from rlx.environments import CartPole; CartPole()",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
