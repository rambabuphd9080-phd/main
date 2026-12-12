# architecture/

The core VKLNet model definition.

| File | Purpose |
|---|---|
| `vector_kuramoto.py` | Full VKLNet architecture: `VectorStateEmbedding`, `SkewGenerator`, `VectorCouplingHead`, `LoheODELayer` (RK4 integration), order-parameter/pairwise-synchrony computation, `CustomAttentionBlock`, optional `SalienceGate`, and the `ClassificationHead`. See the root `README.md` for the full algorithm description. |
