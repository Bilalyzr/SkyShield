# SkyShield — Recorded Backup Demo Video Workflow Guide

Status: Non-Operational / Simulation Only | PRD v1.1 (Phase 6 · Viva Guide §4.1)

Record a 3–5 minute pre-recorded fallback at least 48 hours before the viva on the actual viva machine.

## Recording Checklist

| Section | Duration | What to Show |
|---|---|---|
| Architecture & Safety | 30 s | RESEARCH PROTOTYPE banner, ZULU clock |
| Clean Baseline | 45 s | Launch replay, emerald aircraft, latency KPI |
| Attack Injection | 2 min | Inject drift, crimson, Inspector Drawer (SHAP + physics) |
| Ghost Attack | 30 s | Inject ghost, explain why physics alone misses it |
| SOC Threat Log | 45 s | Filter critical, SHAP inspect, CSV export |
| Robustness Lab | 1 min | E3/E4/E5/E9 charts, E9 agreement = 1.00 |

## Export Settings

- **Format**: MP4, H.264, 1080p
- **Duration**: 3–5 minutes
- **Target file**: `docs/slides/skyshield_demo_backup.mp4`
- **Size target**: Compress to under 100 MB for sharing

## Automated Screenshot Capture (Alternative)

```bash
pip install -r requirements-verify.txt && playwright install chromium
python scripts/verify_console.py --url http://127.0.0.1:8000/ \
  --screenshots data/artifacts/screenshots/
```

## Verification

Play back the recording on the viva room machine (not just your laptop). Confirm audio is audible and text is readable at projected resolution.
