import jax
import jax.numpy as jnp
import time
from thrml import SpinNode, Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

nodes = [SpinNode() for _ in range(5)]
edges = [(nodes[i], nodes[i+1]) for i in range(4)]
weights = jnp.ones((4,)) * 0.5
beta = jnp.array(1.0)
free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]
schedule = SamplingSchedule(n_warmup=100, n_samples=1000, steps_per_sample=2)

@jax.jit
def compute_step(biases, k_init, k_samp):
    model = IsingEBM(nodes, edges, biases, weights, beta)
    program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])
    init_state = hinton_init(k_init, model, free_blocks, ())
    samples = sample_states(k_samp, program, schedule, init_state, [], [Block(nodes)])
    return jnp.mean(samples[0], axis=0)

key = jax.random.key(42)
biases = jnp.array([0.1, 0.2, 0.3, 0.4, 0.5])

print("Running uncompiled vs compiled...")
# Warmup
key, k1, k2 = jax.random.split(key, 3)
res = compute_step(biases, k1, k2)
print("Warmup done.")

start = time.time()
for _ in range(10):
    key, k1, k2 = jax.random.split(key, 3)
    res = compute_step(biases, k1, k2)
    # block until ready
    res.block_until_ready()
end = time.time()

print(f"JIT 10 iterations took: {end - start:.4f}s")
