import json
from pathlib import Path

import streamlit as st

from ai_engine import generate_creative_brief, load_scraped_json, refine_with_gemini
from ai_engine import generate_image_from_prompt

from ai_engine import generate_animation_from_image

st.set_page_config(
    page_title="Excellence Tech GenAI Studio",
    page_icon="🎬",
    layout="wide",
)

st.title("Web-to-GenAI Content Studio")
st.caption("Load your scraped JSON, cache creative briefs, and generate image/animation prompts.")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_JSON = str(BASE_DIR / "excellencetechnology.in_brain.json")

if "scraped_data" not in st.session_state:
    st.session_state.scraped_data = None

if "creative_brief" not in st.session_state:
    st.session_state.creative_brief = None

if "generated_image" not in st.session_state:
    st.session_state.generated_image = None

if "generated_video" not in st.session_state:
    st.session_state.generated_video = None

with st.sidebar:
    st.header("1. Scraped JSON Data")
    json_filename = st.text_input("JSON File Path", value=DEFAULT_JSON)

    if st.button("Load JSON File", type="primary"):
        try:
            st.session_state.scraped_data = load_scraped_json(
                json_filename.strip() or DEFAULT_JSON
            )
            st.success("Loaded JSON data!")
        except Exception as exc:
            st.error(f"Could not load JSON: {exc}")

    st.divider()
    st.header("2. Optional Gemini Refinement")
    gemini_key = st.text_input("Gemini API Key (optional)", type="password")
    use_gemini_refine = st.checkbox("Refine prompts with Gemini", value=False)

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("Loaded JSON Preview")
    data = st.session_state.scraped_data

    if data:
        company = data.get("company_name") or "N/A"
        services_count = len(data.get("products_and_services", []))
        differentiators_count = len(data.get("key_differentiators", []))

        st.write(f"**Company:** {company}")
        st.write(
            f"**Programs/Services:** {services_count} | "
            f"**Key Highlights:** {differentiators_count}"
        )

        json_str = json.dumps(data, indent=2, ensure_ascii=False)
        st.json(data, expanded=False)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name=json_filename.strip() or DEFAULT_JSON,
            mime="application/json",
        )
    else:
        st.info(f"Click **Load JSON File** in the sidebar to load `{DEFAULT_JSON}`.")

with col_right:
    st.subheader("Generative Brief & Prompts")
    user_goal = st.text_area(
        "What visual or animation do you want to create?",
        value="Create a promotional visual for industrial training and AI combo courses.",
        height=90,
    )
    style_notes = st.text_input(
        "Visual style / mood",
        value="clean, modern, pastel-accented editorial visual",
    )
    use_cache = st.checkbox("Use local cache (recommended)", value=True)

    if st.button("Generate Creative Brief"):
        if not st.session_state.scraped_data:
            st.warning("Please load your JSON file first.")
        else:
            with st.spinner("Generating creative brief..."):
                brief = generate_creative_brief(
                    scraped_data=st.session_state.scraped_data,
                    user_goal=user_goal.strip(),
                    style_notes=style_notes.strip() or "clean, modern, warm editorial visual",
                    use_cache=use_cache,
                )
                if use_gemini_refine and gemini_key.strip():
                    brief["image_prompt"] = refine_with_gemini(
                        brief["image_prompt"], api_key=gemini_key.strip()
                    )
                    brief["animation_prompt"] = refine_with_gemini(
                        brief["animation_prompt"], api_key=gemini_key.strip()
                    )

                st.markdown("**Image Prompt**")
                st.code(brief["image_prompt"], language="text", wrap_lines=True)

                st.markdown("**Animation Prompt**")
                st.code(brief["animation_prompt"], language="text", wrap_lines=True)

                st.session_state.creative_brief = brief

    if st.session_state.creative_brief:
        brief = st.session_state.creative_brief
        cache_status = "Loaded from cache" if brief.get("from_cache") else "Newly generated"
        st.caption(f"Status: {cache_status}")

        st.markdown("**Image Prompt**")
        st.code(brief["image_prompt"], language="text")

        st.markdown("**Animation Prompt**")
        st.code(brief["animation_prompt"], language="text")
        st.divider()
        if st.button("Generate Image from Prompt"):
            try:
                with st.spinner("Generating image..."):
                    img_bytes = generate_image_from_prompt(brief["image_prompt"])
                    st.session_state.generated_image = img_bytes
            except Exception as exc:
                st.error(f"Image generation failed: {exc}")

        if st.session_state.generated_image:
            st.image(
                st.session_state.generated_image,
                caption="Generated Visual",
                width="stretch",
            )
            st.download_button(
                label="Download Image",
                data=st.session_state.generated_image,
                file_name="generated_visual.png",
                mime="image/png",
            )

        if st.button("Animate Image (MP4)"):
            try:
                with st.spinner("Rendering smooth motion clip..."):
                    video_bytes = generate_animation_from_image(st.session_state.generated_image)
                st.session_state.generated_video = video_bytes
            except Exception as exc:
                st.error(f"Animation failed: {exc}")

        if st.session_state.generated_video:
            st.video(st.session_state.generated_video)
            st.download_button(
            label="Download Animation (MP4)",
            data=st.session_state.generated_video,
            file_name="promotional_clip.mp4",
            mime="video/mp4",
        )
        with st.expander("View Grounding Context Used"):
            st.text(brief["grounding_context"])