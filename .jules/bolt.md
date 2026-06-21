## 2024-06-21 - JAX JIT and PRNG Keys in High Frequency Loops
**Learning:** Using JAX in a high-frequency loop with dynamic re-instantiation of models incurs severe uncompiled operation overhead. Furthermore, re-seeding PRNG via `secrets.randbits(32)` inside the loop causes significant overhead.
**Action:** Encapsulate core computational steps inside a `@jax.jit` compiled function. Seed the PRNG once outside the loop and use `jax.random.split(key, 3)` internally to efficiently maintain fresh keys across iterations.
