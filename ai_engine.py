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


def summarize_json_context(scraped_data: dict[str, Any] | None) -> str:
    if not scraped_data:
        return ""

    company = scraped_data.get("company_name") or ""
    tagline = scraped_data.get("tagline_or_slogan") or ""
    summary = scraped_data.get("executive_summary") or ""

    services = [
        item.get("name", "")
        for item in scraped_data.get("products_and_services", [])
        if isinstance(item, dict) and item.get("name")
    ]
    highlights = [
        str(item) for item in scraped_data.get("key_differentiators", []) if item
    ]
    locations = (
        scraped_data.get("contact_and_social", {}).get("locations", [])
        if isinstance(scraped_data.get("contact_and_social"), dict)
        else []
    )

    parts = []
    if company:
        parts.append(f"Brand: {company}")
    if tagline:
        parts.append(f"Tagline: {tagline}")
    if summary:
        parts.append(f"Overview: {summary}")
    if services:
        parts.append("Programs/Services: " + ", ".join(services[:5]))
    if highlights:
        parts.append("Key Highlights/Achievements: " + ", ".join(highlights[:4]))
    if locations:
        parts.append("Locations: " + ", ".join(str(loc) for loc in locations[:4]))

    return " | ".join(parts)


def generate_creative_brief(
    scraped_data: dict[str, Any] | None,
    user_goal: str,
    style_notes: str = "",
    use_cache: bool = True,
) -> dict[str, Any]:
    context_summary = summarize_json_context(scraped_data)

    if scraped_data:
        company = scraped_data.get("company_name", "")
        services = [
            s.get("name", "")
            for s in scraped_data.get("products_and_services", [])
            if isinstance(s, dict) and s.get("name")
        ]
        highlights = [
            str(h) for h in scraped_data.get("key_differentiators", []) if h
        ]
        locations = (
            scraped_data.get("contact_and_social", {}).get("locations", [])
            if isinstance(scraped_data.get("contact_and_social"), dict)
            else []
        )

        # Build rich grounding details from the JSON
        detail_bits = []
        if company:
            detail_bits.append(f"for {company}")
        if services:
            detail_bits.append(f"featuring {', '.join(services[:3])}")
        if locations:
            detail_bits.append(f"at {', '.join(str(x) for x in locations[:2])}")
        if highlights:
            detail_bits.append(f"highlighting {', '.join(highlights[:2])}")

        json_enrichment = ", ".join(detail_bits)
        image_prompt = (
            f"{user_goal}, {json_enrichment}, {style_notes}, "
            f"clean layout, high resolution"
        ).strip(", ")
        animation_prompt = (
            f"Smooth camera pan and gentle motion graphics {json_enrichment}. "
            f"Concept: {user_goal}. Style: {style_notes}."
        )
    else:
        # Pure prompt-only mode (no JSON loaded)
        image_prompt = f"{user_goal}, {style_notes}, high clarity, balanced composition".strip(", ")
        animation_prompt = f"Smooth camera pan and subtle motion graphics: {user_goal}. Style: {style_notes}."

    return {
        "image_prompt": image_prompt,
        "animation_prompt": animation_prompt,
        "context_used": context_summary or "None (Prompt-only mode)",
    }


def _get_cache_path(cache_key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"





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

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "16:9 (Landscape / Banner)": (768, 432),
    "1:1 (Square / Post)": (640, 640),
    "9:16 (Vertical / Reel)": (432, 768),
}


def add_poster_banner(
    image_bytes: bytes,
    headline: str = "",
    subheadline: str = "",
) -> bytes:
    """
    Overlay a crisp bottom/top banner with readable text using Pillow.
    Returns original image bytes if no text is provided.
    """
    headline = headline.strip()
    subheadline = subheadline.strip()
    if not headline and not subheadline:
        return image_bytes

    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    w, h = img.size

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    bar_height = max(int(h * 0.22), 70)
    bar_top = h - bar_height
    draw.rectangle([0, bar_top, w, h], fill=(15, 23, 42, 205))  # dark slate translucent bar

    font_title = ImageFont.load_default(size=max(int(bar_height * 0.28), 18))
    font_sub = ImageFont.load_default(size=max(int(bar_height * 0.18), 13))

    pad_x = max(int(w * 0.04), 16)
    cur_y = bar_top + max(int(bar_height * 0.16), 10)

    if headline:
        draw.text((pad_x, cur_y), headline, fill=(255, 255, 255, 255), font=font_title)
        cur_y += max(int(bar_height * 0.36), 24)

    if subheadline:
        draw.text((pad_x, cur_y), subheadline, fill=(226, 232, 240, 245), font=font_sub)

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    buf = io.BytesIO()
    combined.save(buf, format="PNG")
    return buf.getvalue()


def generate_animation_from_image(
    image_bytes: bytes,
    duration_sec: float = 4.0,
    fps: int = 24,
    motion_style: str = "zoom_in",
) -> bytes:
    """
    Create a smooth MP4 clip from image bytes with selectable motion:
    'zoom_in', 'zoom_out', 'pan_right', or 'pan_left'.
    """
    import tempfile
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image

    base_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = base_img.size
    width += width % 2
    height += height % 2
    base_img = base_img.resize((width, height), Image.Resampling.LANCZOS)

    total_frames = max(int(duration_sec * fps), 12)
    frames: list[np.ndarray] = []

    for i in range(total_frames):
        t = i / max(total_frames - 1, 1)

        if motion_style == "zoom_out":
            scale = 1.10 - (0.10 * t)
            cx, cy = 0.5, 0.5
        elif motion_style == "pan_right":
            scale = 1.08
            cx, cy = 0.35 + (0.30 * t), 0.5
        elif motion_style == "pan_left":
            scale = 1.08
            cx, cy = 0.65 - (0.30 * t), 0.5
        else:  # "zoom_in"
            scale = 1.0 + (0.08 * t)
            cx, cy = 0.5 + (0.08 * t), 0.5

        crop_w = int(round(width / scale))
        crop_h = int(round(height / scale))
        max_x = max(width - crop_w, 0)
        max_y = max(height - crop_h, 0)

        left = int(round(max_x * max(0.0, min(1.0, cx))))
        top = int(round(max_y * max(0.0, min(1.0, cy))))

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
