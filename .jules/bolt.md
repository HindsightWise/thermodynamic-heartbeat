## 2025-02-18 - JAX JIT Compilation in High-Frequency Daemon Loops
**Learning:** Instantiating Equinox modules (like IsingEBM) and running uncompiled sample_states inside a continuous while loop incurs massive JAX dispatch overhead (~1.4s per loop).
**Action:** Move invariant components (nodes, schedule) outside the loop and encapsulate core sampling steps in a @jax.jit compiled function. Also, initialize the PRNG key once and use jax.random.split(key, 3) inside the loop.
