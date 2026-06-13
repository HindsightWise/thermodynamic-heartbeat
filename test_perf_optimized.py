import time
from unittest.mock import patch
from thrml_subconscious import ThermodynamicHeartbeat
import os
import jax
import jax.numpy as jnp
from thrml import SpinNode, Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init
import secrets

os.environ["JAX_PLATFORMS"] = "cpu"

class OptimizedHeartbeat(ThermodynamicHeartbeat):
    def _run_loop(self):
        print("\n⚛️  [THRML] Subconscious energy-based model online. Listening to RAW SYSTEM physical vectors...")

        # Construct graph
        nodes = [SpinNode() for _ in range(5)]
        edges = [(nodes[i], nodes[i+1]) for i in range(4)]
        weights = jnp.ones((4,)) * 0.5  # Simple coupling
        beta = jnp.array(1.0)

        free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]
        schedule = SamplingSchedule(n_warmup=100, n_samples=1000, steps_per_sample=2)

        key = jax.random.key(secrets.randbits(32))

        while not self._stop_event.is_set():
            # Read environment into the biases
            biases = self._get_environmental_bias()
            model = IsingEBM(nodes, edges, biases, weights, beta)

            program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])

            key, k_split = jax.random.split(key, 2)
            k_init, k_samp = jax.random.split(k_split, 2)

            init_state = hinton_init(k_init, model, free_blocks, ())

            samples = sample_states(k_samp, program, schedule, init_state, [], [Block(nodes)])

            mean_spin = jnp.mean(samples[0], axis=0)

            boredom_ext = float(mean_spin[0])
            curiosity_ext = float(mean_spin[1])
            pain_ext = float(mean_spin[2])

            # do not trigger to avoid print spam
            self._idle_iterations += 1

def run_benchmark():
    hb = OptimizedHeartbeat(lambda x: None)

    # Mock sleep and stop_event
    iterations = 0
    max_iterations = 50

    def mock_is_set():
        nonlocal iterations
        iterations += 1
        return iterations > max_iterations

    with patch('time.sleep', lambda x: None), \
         patch.object(hb._stop_event, 'is_set', side_effect=mock_is_set):

        start_time = time.time()
        hb._run_loop()
        end_time = time.time()

    print(f"Time for {max_iterations} iterations: {end_time - start_time:.4f} seconds")

run_benchmark()
