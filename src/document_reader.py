import io
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_DIR / "data" / "documents"
LINKS_FILE = DOCUMENTS_DIR / "links.txt"


def read_link(name, url):
    """Download a web page (or a PDF link) and return it as chunks of readable text."""
    response = requests.get(url, timeout=30, headers={"User-Agent": "advising-prototype"})
    response.raise_for_status()

    if url.lower().endswith(".pdf") or "pdf" in response.headers.get("content-type", ""):
        reader = PdfReader(io.BytesIO(response.content))
        return [{"source": name, "page": number, "text": page.extract_text() or ""}
                for number, page in enumerate(reader.pages, start=1)]

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()  # remove menus and code, keep the readable text
    lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]

    chunks, current = [], ""
    for line in lines:
        current += line + "\n"
        if len(current) > 1500:  # about one short section per chunk
            chunks.append(current)
            current = ""
    if current.strip():
        chunks.append(current)
    return [{"source": name, "page": f"part {i}", "text": c.strip()}
            for i, c in enumerate(chunks, start=1)]


def load_links():
    """Read data/links.txt. One link per line, either 'Name | https://...' or just the link."""
    documents = []
    if not LINKS_FILE.exists():
        return documents
    for line in LINKS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "|" in line:
            name, url = [part.strip() for part in line.split("|", 1)]
        else:
            name = url = line
        try:
            found = read_link(name, url)
            if sum(len(d["text"]) for d in found) < 200:
                print(f"WARNING: almost no text from {url} (login page or JavaScript page?)")
            documents.extend(d for d in found if d["text"].strip())
        except Exception as error:
            print(f"WARNING: could not read {url}: {error}")
    return documents


def load_handbooks():
    documents = []
    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))
    for pdf_file in pdf_files:
        reader = PdfReader(pdf_file)
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append({"source": pdf_file.name, "page": page_number, "text": text})
    documents.extend(load_links())
    return documents


if __name__ == "__main__":
    handbooks = load_handbooks()
    print(f"PDF pages loaded: {len(handbooks)}")
    for document in handbooks:
        print(f"{document['source']} - Page {document['page']}")
