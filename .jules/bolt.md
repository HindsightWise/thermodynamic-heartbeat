## 2024-05-24 - Hoisting JAX PRNG Seeds
**Learning:** When using JAX in high-frequency loops, re-seeding the PRNG directly with secrets or time on every iteration incurs significant performance overhead and can yield duplicate PRNG keys if iterating faster than 1 second.
**Action:** Seed the initial key once outside the loop using secrets.randbits(32) and use jax.random.split inside the loop to generate subsequent keys efficiently.
