from ai_engine import generate_creative_brief, generate_image_from_prompt, load_scraped_json


def main() -> None:
    data = load_scraped_json("excellencetechnology.in_brain.json")
    brief = generate_creative_brief(
        scraped_data=data,
        user_goal="a lotus flower in a serene pond, with soft morning light and gentle ripples, emphasizing tranquility and natural beauty",
        style_notes="clean, modern, pastel-accented editorial visual",
        use_cache=True,
    )
    print("Image Prompt:\n", brief["image_prompt"])

    img_bytes = generate_image_from_prompt(brief["image_prompt"])
    output_file = "test_output.png"
    with open(output_file, "wb") as f:
        f.write(img_bytes)

    print(f"Saved {len(img_bytes)} bytes to {output_file}")


if __name__ == "__main__":
    main()