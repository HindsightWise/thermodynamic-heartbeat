import time
import os
import secrets
os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp

from thrml_subconscious import ThermodynamicHeartbeat
from thrml import SpinNode, Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

class ThermodynamicHeartbeatOpt(ThermodynamicHeartbeat):
    def _run_loop(self):
        print("\n⚛️  [THRML] Subconscious energy-based model online. Listening to RAW SYSTEM physical vectors...")

        # Invariant components
        nodes = [SpinNode() for _ in range(5)]
        edges = [(nodes[i], nodes[i+1]) for i in range(4)]
        weights = jnp.ones((4,)) * 0.5
        beta = jnp.array(1.0)
        free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]
        schedule = SamplingSchedule(n_warmup=100, n_samples=1000, steps_per_sample=2)
        all_nodes_block = [Block(nodes)]

        key = jax.random.key(secrets.randbits(32))

        @jax.jit
        def compute_mean_spin(biases, k_init, k_samp):
            model = IsingEBM(nodes, edges, biases, weights, beta)
            program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])
            init_state = hinton_init(k_init, model, free_blocks, ())
            samples = sample_states(k_samp, program, schedule, init_state, [], all_nodes_block)
            return jnp.mean(samples[0], axis=0)

        while not self._stop_event.is_set():
            biases = self._get_environmental_bias()
            key, k_init, k_samp = jax.random.split(key, 3)
            mean_spin = compute_mean_spin(biases, k_init, k_samp)

            boredom_ext = float(mean_spin[0])
            curiosity_ext = float(mean_spin[1])
            pain_ext = float(mean_spin[2])

            # just mock sleep and increment idle
            self._idle_iterations += 1
            time.sleep(self.interval)

class DummyTrigger:
    def __init__(self):
        self.count = 0
    def __call__(self, msg):
        pass

hb = ThermodynamicHeartbeatOpt(DummyTrigger())

original_sleep = time.sleep
def mock_sleep(t):
    pass
time.sleep = mock_sleep

count = [0]
def mock_is_set():
    if count[0] >= 100:
        return True
    count[0] += 1
    return False
hb._stop_event.is_set = mock_is_set

start = time.time()
hb._run_loop()
end = time.time()
print(f"Total time for 100 iterations: {end - start:.4f} seconds")
