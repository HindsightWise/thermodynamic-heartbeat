## 2024-05-21 - JAX PRNG Seeding Overhead
**Learning:** Using `int(time.time())` or `secrets.randbits` directly inside high-frequency JAX sampling loops incurs massive OS-level entropy overhead and yields duplicate PRNG keys if iterating < 1 second.
**Action:** Seed the initial JAX PRNG key once outside the loop with `secrets.randbits(32)`, and use `jax.random.split` efficiently inside the loop for subsequent keys.
