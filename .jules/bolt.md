## 2024-05-24 - Static Object Allocation Overhead in Sampling Loops
**Learning:** In the `thrml_subconscious.py` loop, instantiating structural components (nodes, edges, weights, schedule, blocks) dynamically inside the main sampling loop incurs roughly a 2x performance penalty over 1000 iterations due to redundant object allocation and garbage collection.
**Action:** Always move static, non-data-dependent configurations and parameters out of high-frequency execution or sampling loops to reduce memory allocation overhead.
