import hashlib
import json
import os
from pathlib import Path
from typing import Any

import io
import requests
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".ai_cache"
load_dotenv(BASE_DIR / ".env")



def load_scraped_json(
    filepath: str = str(BASE_DIR / "excellencetechnology.in_brain.json"),
) -> dict[str, Any]:
    """Load scraped Excellence Technology JSON data from disk."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def build_context_summary(scraped_data: dict[str, Any], max_chars: int = 3000) -> str:
    """Convert Excellence Technology JSON into a compact text summary for prompts."""
    company = scraped_data.get("company_name", "Excellence Technology")
    tagline = scraped_data.get("tagline_or_slogan", "")
    summary = scraped_data.get("executive_summary", "")

    services = [
        item.get("name", "")
        for item in scraped_data.get("products_and_services", [])
        if isinstance(item, dict) and item.get("name")
    ]
    differentiators = scraped_data.get("key_differentiators", [])
    locations = scraped_data.get("contact_and_social", {}).get("locations", [])
    faqs = scraped_data.get("faq_and_agent_context", [])

    lines = [
        f"Company: {company}",
        f"Tagline: {tagline}" if tagline else "",
        f"Overview: {summary}" if summary else "",
        "Programs & Services: " + (", ".join(services) if services else "N/A"),
        "Key Highlights: " + (" | ".join(differentiators[:5]) if differentiators else "N/A"),
        "Locations: " + (", ".join(locations[:6]) if locations else "N/A"),
        "Key Info: " + (" | ".join(faqs[:3]) if faqs else "N/A"),
    ]

    compact = "\n".join(line for line in lines if line)
    return compact[:max_chars]


def _get_cache_path(cache_key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"


def generate_creative_brief(
    scraped_data: dict[str, Any],
    user_goal: str,
    style_notes: str = "clean, modern, warm editorial visual",
    use_cache: bool = True,
) -> dict[str, Any]:
    """
    Generate image and animation prompts grounded in Excellence Technology's JSON,
    using local caching to avoid repeated work.
    """
    context_text = build_context_summary(scraped_data)
    cache_payload = json.dumps(
        {
            "context": context_text,
            "goal": user_goal,
            "style": style_notes,
        },
        sort_keys=True,
    )
    cache_file = _get_cache_path(cache_payload)

    if use_cache and cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
            cached["from_cache"] = True
            return cached

    company = scraped_data.get("company_name") or "Excellence Technology"
    services = [
        item.get("name", "")
        for item in scraped_data.get("products_and_services", [])[:3]
        if isinstance(item, dict) and item.get("name")
    ]
    focus_topic = ", ".join(services) if services else company

    brief = {
        "from_cache": False,
        "company": company,
        "goal": user_goal,
        "target_topic": focus_topic,
        "visual_style": style_notes,
        "image_prompt": (
        f"{user_goal}, {style_notes}, inspired by {company} ({focus_topic}), "
        f"high clarity, balanced composition, no cluttered text"
        ),
        "animation_prompt": (
            f"Smooth camera pan and gentle motion graphics introducing {company} and {focus_topic}, "
            f"aligned with goal: {user_goal}"
        ),
        "grounding_context": context_text,
    }

    if use_cache:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(brief, f, indent=2, ensure_ascii=False)

    return brief


def refine_with_gemini(prompt_text: str, api_key: str | None = None) -> str:
    """Optional prompt polish via Gemini; returns original text if key is not set."""
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        return prompt_text

    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt_text,
        )
        return response.text or prompt_text
    except Exception:
        return prompt_text

def generate_image_from_prompt(
    prompt: str,
    model_id: str = "runwayml/stable-diffusion-v1-5",
    width: int = 768,
    height: int = 512,
) -> bytes:
    """
    Generate image bytes from a prompt.
    Uses local/Colab CUDA GPU with diffusers if available, otherwise falls back
    to Pollinations.ai so it still works on CPU/VS Code without a GPU.
    """
    try:
        import torch
        from diffusers import StableDiffusionPipeline

        if torch.cuda.is_available():
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
            ).to("cuda")
            image = pipe(prompt, width=width, height=height).images[0]
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        pass

    if not prompt.strip():
        raise ValueError("The image prompt cannot be empty.")

    encoded_prompt = requests.utils.quote(prompt, safe="")
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={width}&height={height}&nologo=true"
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Image service could not be reached: {exc}") from exc

    content_type = response.headers.get("Content-Type", "").lower()
    if "image/" not in content_type:
        raise RuntimeError(
            "Image service returned an invalid response "
            f"(HTTP {response.status_code}, {content_type or 'no content type'})."
        )
    if not response.content:
        raise RuntimeError("Image service returned an empty image.")
    return response.content
def generate_animation_from_image(
    image_bytes: bytes,
    duration_sec: float = 4.0,
    fps: int = 24,
) -> bytes:
    """
    Create a smooth slow-zoom/pan MP4 clip from PNG/JPG image bytes.
    Requires `imageio` (with `imageio-ffmpeg`) and `Pillow`.
    """
    import tempfile
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image

    base_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = base_img.size
    # Ensure even dimensions for H.264/MP4 encoders
    width += width % 2
    height += height % 2
    base_img = base_img.resize((width, height), Image.Resampling.LANCZOS)

    total_frames = max(int(duration_sec * fps), 12)
    frames: list[np.ndarray] = []

    for i in range(total_frames):
        progress = i / max(total_frames - 1, 1)
        scale = 1.0 + (0.08 * progress)  # gentle 8% zoom-in
        crop_w = int(round(width / scale))
        crop_h = int(round(height / scale))

        # Slight smooth pan toward center-right
        max_x = max(width - crop_w, 0)
        max_y = max(height - crop_h, 0)
        left = int(round(max_x * (0.5 + 0.15 * progress)))
        top = int(round(max_y * 0.5))

        cropped = base_img.crop((left, top, left + crop_w, top + crop_h))
        resized = cropped.resize((width, height), Image.Resampling.LANCZOS)
        frames.append(np.asarray(resized))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        iio.imwrite(tmp_path, np.stack(frames), fps=fps, codec="libx264")
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        Path(tmp_path).unlink(missing_ok=True)
        
if __name__ == "__main__":
    data = load_scraped_json(str(BASE_DIR / "excellencetechnology.in_brain.json"))
    result = generate_creative_brief(
        data,
        user_goal="Create a promotional visual for industrial training and AI combo courses",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))