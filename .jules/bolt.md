## 2024-04-22 - Loop Optimization for JAX Data Structures
**Learning:** In continuous thermodynamic polling loops, instantiating JAX data structures (like SpinNode, Block, SamplingSchedule) repeatedly causes significant overhead due to object allocation and GC. Static graph structures should always be initialized outside the loop when evaluating dynamic data via JAX models.
**Action:** Always identify and lift static structure components out of infinite background loops, especially when working with pseudo-static AI/EBM graphs.
