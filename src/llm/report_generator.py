"""
LLM-assisted medical report generation.

Uses the Anthropic Messages API (Claude) to turn structured model output
(prediction, confidence, per-class probabilities) into a readable,
disclaimer-carrying draft report for a clinician to review.

If no ANTHROPIC_API_KEY is configured, falls back to a deterministic
template-based report so the rest of the system (API/DB/UI) remains fully
testable offline.
"""
import os
from datetime import datetime, timezone

from src import config

SYSTEM_PROMPT = """You are an AI assistant helping a radiologist draft a
preliminary, structured report from an automated image-classification
model's output. You are NOT making a diagnosis yourself; you are
summarizing the model's statistical output in clear clinical language.

Rules:
- Always state this is an AI-generated DRAFT that requires review and
  sign-off by a licensed clinician before any clinical use.
- Do not invent findings that are not implied by the provided data.
- Keep tone neutral, precise, and non-alarming.
- Structure the report with these sections: Summary, Model Findings,
  Confidence & Limitations, Recommended Next Steps, Disclaimer.
- Keep it under 300 words.
"""


def _template_fallback(prediction: dict, patient_context: str = "") -> str:
    pred_class = prediction["predicted_class"]
    conf = prediction["confidence"] * 100
    probs = prediction["class_probabilities"]
    probs_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in probs.items())

    return f"""AI-ASSISTED DRAFT REPORT (template mode - no LLM API key configured)

Summary:
The automated model classified the submitted image as "{pred_class}"
with {conf:.1f}% confidence.

Model Findings:
Class probabilities — {probs_str}. The Grad-CAM heatmap highlights the
image regions that most influenced this prediction; please review it
alongside this report.

Confidence & Limitations:
This model is a demonstration classifier and has not been clinically
validated. Confidence scores reflect the model's internal certainty only
and do not equate to diagnostic certainty.

Recommended Next Steps:
Please have a licensed clinician review the original image, the Grad-CAM
overlay, and correlate with patient history and other clinical findings
before making any care decisions.{(' Patient context provided: ' + patient_context) if patient_context else ''}

Disclaimer:
This report was generated automatically by an AI system and has NOT been
reviewed by a medical professional. It is not a diagnosis and must not be
used for clinical decision-making without expert review.
Generated at {datetime.now(timezone.utc).isoformat()}Z.
"""


def generate_report(prediction: dict, patient_context: str = "") -> str:
    """
    prediction: dict from src.model.predict.predict_image (minus the image blob)
    patient_context: optional free-text context supplied by the user
    """
    api_key = os.environ.get(config.ANTHROPIC_API_KEY_ENV)
    if not api_key:
        return _template_fallback(prediction, patient_context)

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        probs = prediction["class_probabilities"]
        probs_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in probs.items())
        user_prompt = f"""Model output:
- Predicted class: {prediction['predicted_class']}
- Confidence: {prediction['confidence']*100:.1f}%
- Class probabilities: {probs_str}

Additional patient context provided by clinician (may be empty): {patient_context or "None provided"}

Please draft the structured report as instructed."""

        resp = client.messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text_parts = [block.text for block in resp.content if block.type == "text"]
        return "\n".join(text_parts).strip()
    except Exception as e:
        fallback = _template_fallback(prediction, patient_context)
        return f"[LLM call failed: {e}. Showing template fallback report below.]\n\n{fallback}"
