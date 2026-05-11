## 2024-05-24 - Optimize high-frequency JAX instantiation and PRNG overhead
**Learning:** Re-seeding JAX PRNG with `time.time()` and recreating static EBM graph structures (nodes, edges, schedules) inside high-frequency loops introduces significant garbage collection and allocation overhead specific to this JAX Apple Metal/CPU fallback implementation.
**Action:** Always instantiate static variables (like JAX schedules, weights, and blocks) outside the `while` loop. Seed the PRNG once with `secrets.randbits(32)`, and use `jax.random.split` iteratively inside the loop.
