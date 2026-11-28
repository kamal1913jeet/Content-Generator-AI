# Web-to-GenAI Promotional Content Studio
https://personal-ai-content-generator-tool.streamlit.app/
A modular Streamlit web application built in Python that ingests structured website JSON data, builds context-grounded creative briefs and prompts with local caching, generates promotional visuals, and exports smooth zoom/pan MP4 motion clips.

## Key Features
- **JSON Context Grounding:** Loads structured business/course data (defaulting to `excellencetechnology.in_brain.json`) and summarizes company overview, offerings, highlights, locations, and FAQs into prompt context.
- **Prompt Generation & Caching:** Generates tailored image and animation prompts with local SHA-256 caching (`.ai_cache/`) to avoid redundant runs, plus optional Gemini prompt refinement.
- **Image Generation:** Supports GPU inference (`diffusers` + `torch` on CUDA) with a fallback image endpoint for CPU/lightweight testing.
- **Still-to-Video Animation (MP4):** Converts generated still images into smooth zoom/pan `.mp4` clips using `imageio`, `imageio-ffmpeg`, and `Pillow`, with in-app preview and download.

## Project Structure
- `app.py` — Streamlit user interface for loading JSON, generating prompts, creating images, and exporting MP4 animations.
- `ai_engine.py` — JSON loading, context summarization, prompt caching, optional Gemini refinement, image generation, and MP4 animation rendering.
- `excellencetechnology.in_brain.json` — Sample structured source dataset.
- `requirements.txt` — Python dependencies.

## Quickstart
1. Install dependencies:
   ```bash
   pip install -r requirements.txt

