# sanity_tests/

Component-level correctness checks for the physics layers, run on synthetic data before
trusting results on real data.

| File | Purpose |
|---|---|
| `test_kuramoto_sanity.py` | Sanity check for the core Kuramoto/Lohe coupling dynamics |
| `test_coupling_head_sanity.py` | Sanity check for `VectorCouplingHead` |
| `test_vkl_sanity.py` | End-to-end VKLNet forward-pass sanity check |
