# training_baselines/

Training scripts for VKLNet and every baseline/comparison model, plus the earlier
architecture-generation exploration history.

| File | Purpose |
|---|---|
| `final_checkpoint_run_v2_attn.py` | **Headline training run** — VKLNet with attention, the model used for all main reported results |
| `final_checkpoint_run.py` | Earlier checkpointed training run (pre-attention) |
| `kuranet_fog_run.py` | Baselines: CrossAttn (hand-written transformer), CNN-LSTM, naive concat, classical ML (logistic regression, etc.) |
| `crossattn_50ep_run.py` | CrossAttn baseline, extended 50-epoch run |
| `vkl_attention_run.py`, `vkl_salience_run.py` | VKLNet variants isolating the attention block / salience-gate component |
| `rich_features_run.py`, `selected_features_run.py`, `nonlinear_features_run.py` | Feature-engineering variants (including the nonlinear-interaction-feature augmentation reported in Results) |
| `fusion_dl.py`, `fusion_rigor.py` | Earlier multimodal fusion exploration |
| `kuramoto_fusion.py`, `rmpc_net.py`, `reaction_diffusion.py`, `langevin_resonance.py`, `fog_kuramoto_pilot.py` | Earlier architecture-generation attempts in the documented diagnose-before-redesign history (scalar Kuramoto, reaction-diffusion/Langevin cascade, etc.) that preceded the final vector-Lohe design |
| `ensemble_improvement_attempt.py` | An explored ensembling approach |
| `vklnet_fold0_epoch_log_run.py`, `insert_fig4_loss_curve.py` | Training-curve logging/figure-generation helpers |
