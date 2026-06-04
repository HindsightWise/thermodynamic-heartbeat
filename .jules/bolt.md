## 2024-05-24 - JAX Model Component & PRNG Re-seeding Bottleneck
**Learning:** In the ThermodynamicHeartbeat loop, re-allocating invariant JAX model components (nodes, edges, weights, beta, blocks, schedule) and re-seeding the PRNG on every iteration via system calls causes a significant CPU performance bottleneck.
**Action:** Extract all invariant JAX component allocations outside high-frequency loops. Seed the PRNG once outside the loop and use jax.random.split inside the loop to generate subsequent keys efficiently.
