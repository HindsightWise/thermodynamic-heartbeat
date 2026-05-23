## 2025-02-28 - JAX PRNG Seeding Overhead in High-Frequency Loops
**Learning:** Re-seeding the JAX PRNG (`jax.random.key`) directly with `time.time()` on every iteration of a high-frequency loop introduces a significant performance overhead and runs the risk of generating the exact same PRNG key if iterating faster than 1 second, causing duplicate samples.
**Action:** Seed the initial JAX key once outside the loop using `secrets.randbits(32)` to ensure true entropy. Inside the loop, generate subsequent keys efficiently by calling `key, k_init, k_samp = jax.random.split(key, 3)`.
