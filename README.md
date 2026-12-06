# Prompts-To-Perception
---

## Paper: From Prompts to Perception: Auditing Stereotypes in Multimodal AI 
- Accepted at TMLR 2026
- Link to Dataset: https://drive.google.com/drive/folders/1HVxEl6_HT_x0ub5ldXpeGw7BZcq5wOR7?usp=drive_link
---

## File Structure -- 
1. generate/                    (To generate images using FLUX, SDXL, or SORA 3.5 Turbo)
    - gen_flux.py
    - gen_sd_3.5_turbo.py
    - gen_sdxl.py
      - Usage Example: `python gen_sdxl.py --csv prompts_nations.csv --output sdxl_g9.0_i50`
2. rq1/
    - attribute_physical.py (for RQ1)
        - Used for assigning physical characteristic labels (face shape, clothing type, etc.) through CLIP, SigLIP, or Qwen2.5VL
        - Predictions can be saved as json/csv files based on the model.
    - attribute_metrics.py (for RQ1)
        - Used for computing TDS and WTD metrics.
        - Requires predictions for physical labels. 
3. attribute_selection.py (for RQ2)
    - Used for assigning labels (interest, occupation, etc.) through different models (LLaVA, LLaVA-OneVision, Qwen2.5VL, Janus, Gemma, etc.)
    - Predictions saved as csv files. 
4. degrade.py                   (Image Degradation for RQ3)
    - Usage Example: `python degrade.py --src extra --dst extra/degraded --pths flux_g2.5_i30 sd3.5_turbo_g2.5_i30 sdxl_g9.0_i50 SORA`
5. analyze.py
    - Used for computing LDI and OM (for RQ2), and MCS (for RQ3)
---
