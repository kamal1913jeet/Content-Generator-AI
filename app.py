import json
import streamlit as st
from ai_engine import (
    generate_animation_from_image,
    generate_creative_brief,
    generate_image_from_prompt,
    refine_with_gemini,
)

st.set_page_config(page_title="Web-to-GenAI Content Studio", layout="wide")

if "scraped_data" not in st.session_state:
    st.session_state.scraped_data = None
if "creative_brief" not in st.session_state:
    st.session_state.creative_brief = None
if "generated_image" not in st.session_state:
    st.session_state.generated_image = None
if "generated_video" not in st.session_state:
    st.session_state.generated_video = None

# --- SIDEBAR ---
st.sidebar.header("1. JSON Knowledge Base (Optional)")
uploaded_file = st.sidebar.file_uploader(
    "Upload scraped JSON file",
    type=["json"],
    help="Upload your website JSON to automatically inject brand, courses, locations, and highlights.",
)

if uploaded_file is not None:
    try:
        st.session_state.scraped_data = json.load(uploaded_file)
    except Exception as exc:
        st.sidebar.error(f"Invalid JSON file: {exc}")

if st.session_state.scraped_data is not None:
    if st.sidebar.button("Clear JSON (Switch to Prompt-Only)"):
        st.session_state.scraped_data = None
        st.rerun()

st.sidebar.divider()
st.sidebar.header("2. Optional Gemini Refinement")
gemini_api_key = st.sidebar.text_input("Gemini API Key (optional)", type="password")
use_gemini = st.sidebar.checkbox("Refine prompts with Gemini", value=False)

# --- MAIN PAGE ---
st.title("Web-to-GenAI Content Studio")
st.caption("Generate brand-grounded visuals and MP4 motion clips from a JSON file or a direct prompt.")

col_left, col_right = st.columns([1, 1.3], gap="large")

with col_left:
    st.subheader("Active Data Source")
    data = st.session_state.scraped_data
    if data:
        company = data.get("company_name", "Unknown Brand")
        services = data.get("products_and_services", [])
        highlights = data.get("key_differentiators", [])
        locations = (
            data.get("contact_and_social", {}).get("locations", [])
            if isinstance(data.get("contact_and_social"), dict)
            else []
        )

        st.success(f"JSON Grounding Active: **{company}**")
        st.write(
            f"**Programs/Services:** {len(services)} | "
            f"**Key Highlights:** {len(highlights)} | "
            f"**Locations:** {len(locations)}"
        )
        with st.expander("View Raw JSON Data"):
            st.json(data)
    else:
        st.info(
            "**Prompt-Only Mode Active.**\n\n"
            "Upload a JSON file in the left sidebar anytime if you want the app to "
            "automatically pull company programs, locations, and highlights."
        )

with col_right:
    st.subheader("Generative Brief & Prompts")
    user_goal = st.text_area(
        "What visual or animation do you want to create?",
        value="Create a promotional poster for industrial training for college students",
        height=100,
    )
    style_notes = st.text_input(
        "Visual style / mood",
        value="modern, clean, stylish editorial layout, balanced composition",
    )
    use_cache = st.checkbox("Use local cache (recommended)", value=True)

    if st.button("Generate Creative Brief", type="primary"):
        brief = generate_creative_brief(
            scraped_data=st.session_state.scraped_data,
            user_goal=user_goal,
            style_notes=style_notes,
            use_cache=use_cache,
        )
        if use_gemini and gemini_api_key.strip():
            try:
                brief = refine_with_gemini(brief, api_key=gemini_api_key.strip())
            except Exception as exc:
                st.warning(f"Gemini refinement skipped: {exc}")

        st.session_state.creative_brief = brief
        st.session_state.generated_image = None
        st.session_state.generated_video = None

    if st.session_state.creative_brief:
        brief = st.session_state.creative_brief

        st.markdown("**Image Prompt**")
        st.code(brief["image_prompt"], language="text", wrap_lines=True)

        st.markdown("**Animation Prompt**")
        st.code(brief["animation_prompt"], language="text", wrap_lines=True)

        with st.expander("View Grounding Context Used"):
            st.write(brief.get("context_used", "None"))

        st.divider()
        if st.button("Generate Image from Prompt"):
            try:
                with st.spinner("Generating image..."):
                    st.session_state.generated_image = generate_image_from_prompt(
                        brief["image_prompt"]
                    )
            except Exception as exc:
                st.error(f"Image generation failed: {exc}")

        if st.session_state.generated_image:
            st.image(
                st.session_state.generated_image,
                caption="Generated Visual",
                width="stretch",
            )
            st.download_button(
                label="Download Image (PNG)",
                data=st.session_state.generated_image,
                file_name="generated_visual.png",
                mime="image/png",
            )

            if st.button("Animate Image (MP4)"):
                try:
                    with st.spinner("Rendering smooth motion clip..."):
                        st.session_state.generated_video = generate_animation_from_image(
                            st.session_state.generated_image
                        )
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
