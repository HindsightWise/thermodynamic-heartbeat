## 2024-05-18 - Optimize JAX continuous execution
**Learning:** High-frequency continuous background loops performing array evaluation without `@jax.jit` trigger excessive re-compilation/re-evaluation overhead in JAX, leading to heavy CPU locks and lag in daemon loops.
**Action:** Encapsulate and pre-compile core static node model logic with `@jax.jit` before entering the continuous `while` loop.
