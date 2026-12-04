# SkyShield Model Card

Version: 0.1.0 | PRD Version: 1.1 | Status: Non-Operational / Simulation Only

## Served Component Set
| Component | Trained on |
|---|---|
| XGBoost | Training windows (clean+attacked) |
| Hardened LSTM | Training + PGD adversarial examples |
| Physics rules | Nothing — deterministic |
| Fusion | Training + clean validation windows |

## Intended Use
Academic evaluation only. Not a certified aviation safety system.

## Limitations
- All numbers come from synthetic flights and software attacks.
- No real TEXBAT/OAKBAT recording has been evaluated yet.
- Hardened LSTM still fails 2 in 3 adaptive PGD attempts.
