## 2024-05-24 - JAX Model Loop Redundancy
**Learning:** JAX models and sampling schedules in `thrml` have noticeable overhead when re-instantiated inside high-frequency loops. The garbage collection and array allocations (`jnp.ones`, etc) accumulate.
**Action:** Always extract static components (nodes, edges, weights, schedules) out of `while` loops in Python daemons, even if the model itself needs to be re-instantiated dynamically based on changing parameters (like `biases`).
