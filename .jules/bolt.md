## 2024-05-15 - Hoist Static JAX Allocations out of High-Frequency Loops
**Learning:** JAX array definitions and EBM graph node setups inside a `while` loop (like in `ThermodynamicHeartbeat`) cause massive overhead due to Python-level instantiation and graph rebuilding per cycle.
**Action:** Always extract static arrays (`jnp.ones`, `jnp.array`), object allocations (`SpinNode`, `Block`), and fixed execution configurations (`SamplingSchedule`) outside the while loop in daemon workers.
