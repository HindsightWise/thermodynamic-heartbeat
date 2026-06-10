## 2024-05-24 - JAX Optimization in High-Frequency Loops
**Learning:** Re-instantiating invariant JAX structures (like arrays and nodes) and seeding PRNG with system time inside high-frequency loops causes significant performance overhead and redundant memory allocations.
**Action:** Always instantiate static components outside the loop. Seed the initial PRNG key once outside the loop using `secrets.randbits(32)` and use `jax.random.split` inside the loop to generate subsequent keys efficiently.
