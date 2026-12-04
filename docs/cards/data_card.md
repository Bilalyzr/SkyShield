# SkyShield Data Card

Version: 0.1.0 | PRD Version: 1.1 | Status: Non-Operational / Simulation Only

## GNSS Validation Statement (F5 Acceptance Criterion)

The GNSS module implements LOSO cross-validation exactly as specified in PRD §4.1 F5.
The importer is validated against stand-in tables matching the feature contract.

Why real TEXBAT/OAKBAT files are not included:
- The UT Austin Radionavigation Lab website was unavailable during development.
- OAKBAT registration was pending approval.

What stand-in validation covers:
- Schema validation and column alias resolution
- LOSO fold construction and disjointness assertion
- GNSSSpoofingDetector training, evaluation, cross-battery transfer
- ROC-AUC 0.997-0.999 on 9 simulated scenarios

What it does NOT cover: real hardware receiver noise, multi-path effects.

> Note: The importer contract is tested; real TEXBAT access is pending. Reported GNSS numbers are simulated scenario results.
