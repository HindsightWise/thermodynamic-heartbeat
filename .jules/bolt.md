## 2024-03-24 - JAX Model Component Initialization Overhead
**Learning:** In `thrml_subconscious.py`, allocating JAX structures like `SpinNode`, `Block`, and `IsingEBM` on every tick of the sampling loop creates a major performance bottleneck (taking ~34s for 20 iterations in tests). The underlying graph shapes (nodes, edges, weights, schedule, blocks) are completely invariant across the loop, only the `biases` and the final `IsingSamplingProgram` (which takes the dynamic `model`) are dynamic.
**Action:** Always move static/invariant JAX object initialization (e.g. `nodes`, `edges`, `beta`, `weights`, `free_blocks`, `schedule`) outside of high-frequency loops. This reduces loop execution time significantly (~34s down to ~24s for 20 iterations, almost a 30% speedup).

## 2024-03-24 - PRNG Seeding Overhead in JAX Loops
**Learning:** Re-seeding the JAX PRNG using OS calls (like `jax.random.key(int(time.time()))` or `secrets`) inside a high-frequency loop adds unnecessary system call overhead.
**Action:** Seed the JAX PRNG key once outside the loop, and use `jax.random.split` or `jax.random.fold_in` inside the loop to deterministically but pseudo-randomly generate the required execution keys for that iteration.
