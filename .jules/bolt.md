## 2024-05-24 - JAX JIT and Equinox Modules
**Learning:** Equinox modules like `IsingEBM` and `IsingSamplingProgram` can be safely instantiated inside `@jax.jit` functions because they are registered as PyTrees. This prevents uncompiled operation overhead within high-frequency loops.
**Action:** Always encapsulate model instantiation and sampling steps within `@jax.jit` compiled functions for JAX-based high-frequency loops.
