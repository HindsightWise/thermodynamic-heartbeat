
## 2024-05-15 - JAX Loop Invariant Optimization
**Learning:** Re-instantiating invariant JAX structures (nodes, edges) and using OS-level PRNG calls like `time.time()` inside high-frequency loops introduces severe redundant memory allocations and system call overhead.
**Action:** Move invariant JAX components outside the loop and use `secrets.randbits(32)` to seed the initial key once, then use `jax.random.split` inside the loop for subsequent keys.
