import unittest
from unittest.mock import patch, MagicMock
import sys
import jax.numpy as jnp

sys.modules['jax'] = MagicMock()
sys.modules['jax.numpy'] = MagicMock()
sys.modules['thrml'] = MagicMock()
sys.modules['thrml.models'] = MagicMock()

import thrml_subconscious

class TestThrmlSubconscious(unittest.TestCase):
    def test_run_loop(self):
        hb = thrml_subconscious.ThermodynamicHeartbeat(lambda x: None)
        iters = 2
        def sleep_mock(*args):
            nonlocal iters
            iters -= 1
            if iters <= 0:
                hb._stop_event.set()

        thrml_subconscious.jax.random.split.return_value = [MagicMock(), MagicMock()]
        thrml_subconscious.sample_states.return_value = [jnp.zeros((1000, 5))]

        with patch('time.sleep', side_effect=sleep_mock), \
             patch('psutil.cpu_percent', return_value=50.0), \
             patch('psutil.virtual_memory', return_value=MagicMock(percent=50.0)):

             hb._run_loop()

if __name__ == '__main__':
    unittest.main()
