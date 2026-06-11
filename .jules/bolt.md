## 2024-05-24 - Moving invariant JAX components outside the loop
**Learning:** Instantiating JAX arrays and complex model objects inside a high-frequency loop incurs significant memory allocation overhead.
**Action:** Always move invariant components (nodes, edges, weights, beta, free_blocks, schedule) outside the sampling loop to prevent redundant allocations.

## 2024-05-24 - JAX PRNG Seeding in Loops
**Learning:** Re-seeding the PRNG directly with `secrets` or `time` on every iteration incurs significant performance overhead due to OS system calls.
**Action:** Seed the initial key once outside the loop and use `jax.random.split` inside the loop to generate subsequent keys efficiently.
