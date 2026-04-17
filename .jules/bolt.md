## 2024-05-24 - [Thermodynamic Array Instantiation]
**Learning:** The thermodynamic energy-based model array (IsingEBM nodes, edges, weights) is static and should not be repeatedly instantiated inside high-frequency event loops like `_run_loop`. Doing so causes severe redundant object creation and garbage collection pressure in Python.
**Action:** Always move static arrays and sampling program initialization outside the `while` loop when writing background daemon heartbeat events.
