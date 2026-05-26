import time
import os
os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
from unittest.mock import MagicMock
from thrml_subconscious import ThermodynamicHeartbeat

def benchmark_original():
    hb = ThermodynamicHeartbeat(lambda x: None)
    hb._get_environmental_bias = MagicMock(return_value=jnp.array([0.1, 0.2, 0.3, 0.4, 0.5]))

    start = time.time()
    for _ in range(100):
        from thrml import SpinNode, Block, SamplingSchedule, sample_states
        from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

        nodes = [SpinNode() for _ in range(5)]
        edges = [(nodes[i], nodes[i+1]) for i in range(4)]
        weights = jnp.ones((4,)) * 0.5  # Simple coupling
        beta = jnp.array(1.0)

        biases = hb._get_environmental_bias()
        model = IsingEBM(nodes, edges, biases, weights, beta)

        free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]
        program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])

        key = jax.random.key(int(time.time()))
        k_init, k_samp = jax.random.split(key, 2)

        init_state = hinton_init(k_init, model, free_blocks, ())
        schedule = SamplingSchedule(n_warmup=100, n_samples=1000, steps_per_sample=2)

        samples = sample_states(k_samp, program, schedule, init_state, [], [Block(nodes)])
        mean_spin = jnp.mean(samples[0], axis=0)
    print("Original Time:", time.time() - start)

def benchmark_optimized():
    import secrets
    hb = ThermodynamicHeartbeat(lambda x: None)
    hb._get_environmental_bias = MagicMock(return_value=jnp.array([0.1, 0.2, 0.3, 0.4, 0.5]))

    start = time.time()
    from thrml import SpinNode, Block, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

    # Invariant components
    nodes = [SpinNode() for _ in range(5)]
    edges = [(nodes[i], nodes[i+1]) for i in range(4)]
    weights = jnp.ones((4,)) * 0.5  # Simple coupling
    beta = jnp.array(1.0)
    free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]
    schedule = SamplingSchedule(n_warmup=100, n_samples=1000, steps_per_sample=2)

    key = jax.random.key(secrets.randbits(32))

    for _ in range(100):
        biases = hb._get_environmental_bias()
        model = IsingEBM(nodes, edges, biases, weights, beta)
        program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])

        key, k_init, k_samp = jax.random.split(key, 3)
        init_state = hinton_init(k_init, model, free_blocks, ())

        samples = sample_states(k_samp, program, schedule, init_state, [], [Block(nodes)])
        mean_spin = jnp.mean(samples[0], axis=0)
    print("Optimized Time:", time.time() - start)

if __name__ == '__main__':
    benchmark_original()
    benchmark_optimized()
