from langchain.tools import tool #we can also import tavily from langchain_tavily but have to install langchain-tavily
from dotenv import load_dotenv
from tavily import TavilyClient
import requests
import os
from rich import print
from bs4 import BeautifulSoup
from readability import Document
import trafilatura
import re

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """Search the web for latest, recent and reliable information on a topic. Return Titles, URLs and Content.""" 
    results = tavily.search(query=query, max_results=5)
    
    out = []

    for r in results['results']:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
        )
    
    return "\n----\n".join(out)


@tool
def scrape_url(url: str) -> str:
    """
    Scrape a webpage and extract clean, readable content.
    Uses Trafilatura, Readability, and BeautifulSoup as fallback
    extraction strategies. Includes basic URL security validation.
    """

    from urllib.parse import urlparse
    import ipaddress
    import socket

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    # ── URL validation ────────────────────────────────────
    def validate_url(target_url):
        try:
            parsed = urlparse(target_url)

            if parsed.scheme not in ("http", "https"):
                return False

            if not parsed.hostname or parsed.username or parsed.password:
                return False

            hostname = parsed.hostname

            # Resolve hostname and reject private/internal IPs
            addresses = socket.getaddrinfo(
                hostname, None, type=socket.SOCK_STREAM
            )

            if not addresses:
                return False

            for address in addresses:
                ip = ipaddress.ip_address(address[4][0])

                if not ip.is_global:
                    return False

            return True

        except (ValueError, socket.gaierror, OSError):
            return False

    # ── HTML cleanup ──────────────────────────────────────
    def clean_html(html):
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup([
            "script", "style", "nav", "footer",
            "header", "aside", "form", "noscript",
            "svg", "iframe"
        ]):
            tag.decompose()

        title = (
            soup.title.get_text(strip=True)
            if soup.title else "Untitled Page"
        )

        # Preserve headings, paragraphs and table structure
        for br in soup.find_all("br"):
            br.replace_with("\n")

        text = soup.get_text(separator="\n", strip=True)

        # Normalize whitespace without destroying paragraph breaks
        lines = [
            re.sub(r"[ \t]+", " ", line).strip()
            for line in text.splitlines()
        ]

        return title, "\n".join(
            line for line in lines if line
        )

    try:
        if not validate_url(url):
            return "Error: Invalid or potentially unsafe URL."

        # ── Fetch webpage ──────────────────────────────────
        response = requests.get(
            url,
            headers=headers,
            timeout=(5, 15),
            allow_redirects=True,
            stream=True
        )

        response.raise_for_status()

        # Check final URL after redirects
        if not validate_url(response.url):
            return "Error: Redirected to an unsafe URL."

        # Prevent unexpectedly large downloads
        content_length = response.headers.get("Content-Length")

        if content_length and int(content_length) > 5_000_000:
            return "Error: Webpage exceeds the 5 MB size limit."

        html = response.text
        response.close()

        if not html.strip():
            return "Error: The webpage returned empty content."

        title, fallback_text = clean_html(html)

        # ── Strategy 1: Trafilatura ────────────────────────
        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            include_links=False,
            favor_precision=True
        )

        if extracted and len(extracted.strip()) > 200:
            content = extracted.strip()
            strategy = "Trafilatura"

        else:
            # ── Strategy 2: Readability ────────────────────
            doc = Document(html)
            clean_content = doc.summary()

            read_title, readability_text = clean_html(clean_content)

            if len(readability_text.strip()) > 200:
                content = readability_text
                strategy = "Readability"

                if title == "Untitled Page" and read_title:
                    title = read_title

            else:
                # ── Strategy 3: BeautifulSoup ─────────────
                if not fallback_text.strip():
                    return "Could not extract meaningful content."

                content = fallback_text
                strategy = "BeautifulSoup"

        # ── Final text normalization ──────────────────────
        content = re.sub(r"\n{3,}", "\n\n", content).strip()

        # Limit output for LLM context management
        content = content[:10000]

        return (
            f"Title: {title}\n"
            f"URL: {response.url}\n"
            f"Extraction Method: {strategy}\n\n"
            f"Content:\n{content}"
        )

    except requests.exceptions.Timeout:
        return "Error: Request timed out while scraping the URL."

    except requests.exceptions.HTTPError as e:
        return f"HTTP error: {str(e)}"

    except requests.exceptions.RequestException as e:
        return f"Request error: {str(e)}"

    except Exception as e:
        return f"Scraping error: {str(e)}"