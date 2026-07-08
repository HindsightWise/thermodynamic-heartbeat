## 2024-05-24 - Initial Journal
**Learning:** Initial setup.
**Action:** Ready to rock.
## 2025-02-23 - JIT Compilation in High-Frequency Loops
**Learning:** Instantiating JAX Equinox modules (like IsingEBM) inside a high-frequency while loop incurs significant uncompiled operation overhead.
**Action:** Encapsulate core computational steps and model instantiations inside a `@jax.jit` compiled function, leaving invariant structures (nodes, edges) outside the loop to be captured by closure. Also, use `secrets.randbits(32)` outside the loop and `jax.random.split` inside to avoid PRNG reseeding bottlenecks.
