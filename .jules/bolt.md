## 2026-04-13 - Move static EBM component instantiation outside infinite loop
**Learning:** In high-frequency loops, static objects (like Ising model nodes, edges, weights) shouldn't be recreated on each iteration because this causes redundant allocation and GC overhead.
**Action:** Move static component instantiations out of the loop and reuse them.
