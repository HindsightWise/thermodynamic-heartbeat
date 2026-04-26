## 2024-04-26 - Hoisting Static Topology in EBM Loops
**Learning:** In high-frequency hardware or thermodynamic sampling loops, instantiating static graph topology components (nodes, edges, blocks, schedules) inside the loop causes significant redundant allocation and GC overhead.
**Action:** Always hoist static topology and schedule initializations outside of the sampling loop to optimize performance without affecting dynamic model generation.
