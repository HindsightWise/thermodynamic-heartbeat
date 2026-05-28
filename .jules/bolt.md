## 2024-05-24 - High-Frequency Loop Memory Allocations
**Learning:** Invariant JAX model components (nodes, edges, schedule) in the thermodynamic heartbeat loop cause redundant memory allocations and significant performance overhead when re-instantiated inside the high-frequency run loop. Furthermore, re-seeding JAX PRNG directly with time or secrets on each iteration is a performance degradation.
**Action:** Always hoist invariant graph topologies out of the loop and use `jax.random.split` from an initial seed for subsequent PRNG keys in high-frequency JAX operations.
