import json
import re
from typing import List, Optional
from urllib.parse import urljoin, urlparse

import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ---------------------------------------------------------
# 1. Define the JSON Schema for your AI Agent's Knowledge Base
# ---------------------------------------------------------
class ContactInfo(BaseModel):
    emails: List[str] = Field(default_factory=list, description="Public contact or support email addresses.")
    phones: List[str] = Field(default_factory=list, description="Public phone numbers.")
    locations: List[str] = Field(default_factory=list, description="Office addresses, headquarters, or regions served.")
    social_links: List[str] = Field(default_factory=list, description="Links to LinkedIn, X/Twitter, GitHub, YouTube, etc.")


class ProductOrService(BaseModel):
    name: str = Field(description="Name of the product, service, or platform.")
    description: str = Field(description="Detailed summary of what it does and who it is for.")
    key_features: List[str] = Field(default_factory=list, description="Main features or capabilities.")
    pricing_details: Optional[str] = Field(default=None, description="Pricing tier, model, or free trial details if mentioned.")


class CompanyKnowledgeBase(BaseModel):
    company_name: str = Field(description="Official name of the company.")
    website_url: str = Field(description="Primary URL of the company.")
    tagline_or_slogan: Optional[str] = Field(default=None, description="Primary headline or value proposition.")
    executive_summary: str = Field(description="Comprehensive overview of what the company does, its mission, and core business.")
    industry_and_sector: List[str] = Field(default_factory=list, description="Industries or verticals the company operates in.")
    target_audience: List[str] = Field(default_factory=list, description="Ideal customer profiles, buyer personas, or industries served.")
    products_and_services: List[ProductOrService] = Field(default_factory=list, description="All products, solutions, or services offered.")
    key_differentiators: List[str] = Field(default_factory=list, description="Unique selling points, competitive advantages, or proprietary tech.")
    leadership_and_team: List[str] = Field(default_factory=list, description="Founders, executives, or key team members mentioned.")
    notable_clients_or_partners: List[str] = Field(default_factory=list, description="Customers, case studies, or strategic partners mentioned.")
    contact_and_social: ContactInfo = Field(description="Contact details and social media profiles.")
    faq_and_agent_context: List[str] = Field(
        default_factory=list,
        description="Important operational facts, policies, guarantees, or domain knowledge useful for an AI support/sales agent."
    )


# ---------------------------------------------------------
# 2. Multi-Page Website Scraper
# ---------------------------------------------------------
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

PRIORITY_KEYWORDS = [
    "about", "company", "product", "service", "solution", "platform",
    "feature", "pricing", "plan", "contact", "team", "leadership",
    "customer", "case-study", "faq", "enterprise"
]


def clean_html_to_text(html: str) -> str:
    """Strips boilerplate tags and extracts clean readable text."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "nav", "footer"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def crawl_company_site(base_url: str, max_pages: int = 6) -> dict:
    """Fetches the homepage and up to (max_pages - 1) high-value internal pages."""
    if not base_url.startswith(("http://", "https://")):
        base_url = "https://" + base_url

    parsed_base = urlparse(base_url)
    base_domain = parsed_base.netloc.lower()

    visited = set()
    pages_content = {}
    candidate_links = []

    try:
        resp = requests.get(base_url, headers=HEADERS, timeout=12)
        resp.raise_for_status()
    except Exception as e:
        raise RuntimeError(f"Failed to fetch {base_url}: {e}")

    visited.add(base_url.rstrip("/"))
    pages_content[base_url] = clean_html_to_text(resp.text)[:15000]

    # Discover internal links
    soup = BeautifulSoup(resp.text, "html.parser")
    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"].strip()
        full_url = urljoin(base_url, href).split("#")[0].rstrip("/")
        parsed = urlparse(full_url)

        if (
            parsed.scheme in ("http", "https")
            and parsed.netloc.lower() == base_domain
            and full_url not in visited
            and not re.search(r"\.(pdf|jpg|jpeg|png|gif|zip|mp4|css|js)$", parsed.path, re.I)
        ):
            score = sum(1 for kw in PRIORITY_KEYWORDS if kw in parsed.path.lower() or kw in a_tag.get_text().lower())
            if score > 0 and full_url not in [u for _, u in candidate_links]:
                candidate_links.append((score, full_url))

    # Sort by relevance score and scrape top internal pages
    candidate_links.sort(key=lambda x: x[0], reverse=True)
    for _, link in candidate_links[: max_pages - 1]:
        if link in visited:
            continue
        try:
            r = requests.get(link, headers=HEADERS, timeout=10)
            if r.status_code == 200 and "text/html" in r.headers.get("Content-Type", ""):
                visited.add(link)
                pages_content[link] = clean_html_to_text(r.text)[:12000]
        except Exception:
            continue

    return pages_content


# ---------------------------------------------------------
# 3. Gemini Structured Extraction
# ---------------------------------------------------------
def extract_company_json(api_key: str, base_url: str, scraped_pages: dict) -> dict:
    """Sends scraped website content and forces a strict JSON output."""
    client = genai.Client(api_key=api_key)

    combined_corpus = []
    for url, text in scraped_pages.items():
        combined_corpus.append(f"=== SOURCE URL: {url} ===\n{text}\n")
    full_text = "\n".join(combined_corpus)

    prompt = (
        f"You are an expert business intelligence analyst building a structured JSON knowledge base "
        f"for an AI agent. Extract all factual information about the company at {base_url} from the "
        f"scraped website content below. Do not hallucinate details not present in the text; leave "
        f"lists empty or fields null if unavailable.\n\n{full_text}"
    )

    response = client.models.generate_content(
        model="models/gemini-3.8-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CompanyKnowledgeBase,
            temperature=0.1,
        ),
    )

    return json.loads(response.text)


# ---------------------------------------------------------
# 4. Streamlit User Interface
# ---------------------------------------------------------
st.set_page_config(page_title="Company Intelligence Extractor", page_icon="🧠", layout="wide")

st.title("🧠 Company Website → AI Agent Brain")
st.markdown(
    "Paste any company URL below to scrape its key pages and compile a structured JSON profile "
    "ready to plug into an AI agent workflow."
)

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("API Key", type="password", help="Get your key from Google AI Studio.")
    max_pages = st.slider("Max internal pages to crawl", min_value=1, max_value=12, value=6)
    st.caption("Crawls the homepage plus top internal pages (About, Products, Pricing, Contact, etc.).")

url_input = st.text_input("Company Website URL", placeholder="https://example.com")

if st.button("Extract Company JSON", type="primary", use_container_width=True):
    if not api_key:
        st.error("Please enter your API Key in the sidebar.")
    elif not url_input.strip():
        st.error("Please enter a valid company URL.")
    else:
        try:
            with st.status("Processing website...", expanded=True) as status:
                st.write("🔍 Crawling homepage and discovering internal pages...")
                scraped_data = crawl_company_site(url_input.strip(), max_pages=max_pages)
                st.write(f"✅ Scraped {len(scraped_data)} pages: {', '.join(scraped_data.keys())}")

                st.write("🤖 Extracting structured knowledge base...")
                company_json = extract_company_json(api_key, url_input.strip(), scraped_data)
                status.update(label="Extraction complete!", state="complete", expanded=False)

            st.subheader("Structured JSON Output")
            json_str = json.dumps(company_json, indent=2, ensure_ascii=False)

            st.download_button(
                label="⬇️ Download JSON Knowledge Base",
                data=json_str,
                file_name=f"{urlparse(url_input if '://' in url_input else 'https://' + url_input).netloc}_brain.json",
                mime="application/json",
            )

            st.json(company_json)

        except Exception as e:
            st.error(f"Error: {e}")