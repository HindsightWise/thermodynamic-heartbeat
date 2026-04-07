## 2024-03-24 - [Hoist JAX allocations out of sampling loop]
**Learning:** JAX EBM component instantiations (like nodes, edges, SamplingSchedule) trigger allocations and cause heavy GC pressure if instantiated on every iteration of a thermodynamic sampling loop.
**Action:** Always hoist these static definitions outside `while` loops, defining them only once before the sampling cycle begins.
