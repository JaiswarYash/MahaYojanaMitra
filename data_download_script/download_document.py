"""Discover and download files from the publishers' official document pages."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urljoin, urlsplit

import requests

BASE_DIR = Path(__file__).resolve().parent / "downloads"
DEFAULT_COUNT = 15
MIB = 1024 * 1024
MAX_DOCUMENT_BYTES = 128 * MIB
REQUEST_HEADERS = {
    "User-Agent": "PublicDocumentDownloader/1.0",
    "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.1",
    "Accept-Encoding": "identity",
}



PUBLISHER_PAGES = {
    # Government laws, GRs and notifications

    "Health - government orders":
        "https://phd.maharashtra.gov.in/en/document-category/government-orders/",

    "Education - GR":
        "https://education.maharashtra.gov.in/GR_E.php",

    "Tax - profession tax notifications":
        "https://www.mahagst.gov.in/en/profession-tax-and-allied-acts-notifications",

    "Labour - Acts and Rules":
        "https://labour.maharashtra.gov.in/en/publication/labour-act-rules",

    "Labour - notifications":
        "https://labour.maharashtra.gov.in/en/notifications",
}


# HTML scheme pages: URL and validation phrase are kept separately.
SCHEME_PAGES = {
    "Schemes - Labour (BOCW)":
        "https://mahabocw.in/en/welfare-schemes/",
    "Schemes - Health (MJPJAY)":
        "https://www.jeevandayee.gov.in/MJPJAY/RGJAY.jsp",
    "Schemes - Education (EBC DHE)":
        "https://mahadbt.maharashtra.gov.in/SchemeData/SchemeData?str=E9DDFA703C38E51AA86467549C6E0CFFDFD61E992C8610ED352EC9DEF886C9CD",
    "Schemes - Education (EBC DTE)":
        "https://mahadbt.maharashtra.gov.in/SchemeData/SchemeData?str=E9DDFA703C38E51A7F4D327BDEB7125DE0BA4AE1C51180C272281017EBEF6F7C",
}

SCHEME_MARKERS = {
    "Schemes - Labour (BOCW)": "construction workers",
    "Schemes - Health (MJPJAY)": "Jan Arogya",
    "Schemes - Education (EBC DHE)": "Rajarshi Chhatrapati Shahu Maharaj",
    "Schemes - Education (EBC DTE)": "Rajarshi Chhatrapati Shahu Maharaj",
}

# Direct PDF sources are downloaded directly, not parsed as listing pages.
DIRECT_DOCUMENT_URLS = {
    "Schemes - Farmers (Namo Shetkari GR)":
        "https://gr.maharashtra.gov.in/Site/Upload/Government%20Resolutions/Marathi/202408201425224701.pdf",
}


@dataclass(frozen=True)
class Document:
    publisher: str
    title: str
    filename: str
    url: str
    html_marker: str = ""

    @property
    def file_type(self) -> str:
        return "HTML" if self.html_marker else "PDF"


@dataclass(frozen=True)
class DownloadResult:
    status: str
    detail: str = ""


class PublisherLinks(HTMLParser):
    def __init__(self, html: str):
        super().__init__()
        self.links: list[str] = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href")
        if tag == "a" and href:
            self.links.append(href)


def filename_slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_")[:112].rstrip("_")


def title_from_url(url: str, prefix: str = "", strip_timestamp: bool = True) -> str:
    basename = unquote(Path(urlsplit(url).path).name)
    basename = re.sub(r"\.(pdf|html?)$", "", basename, flags=re.I).strip()
    if strip_timestamp:
        basename = re.sub(r"^\d{9,}[ _-]*", "", basename)
    title = basename.replace("_", " ").replace("-", " ")
    title = " ".join(title.split())
    return f"{prefix} {title}".strip() if title else prefix.strip()


def document_from_link(publisher: str, url: str) -> Document | None:
    parsed = urlsplit(url)
    path = parsed.path.lower()

    if publisher == "Health - government orders":
        if parsed.scheme != "https" or not path.endswith(".pdf"):
            return None
        title = title_from_url(url, "Government Order", strip_timestamp=False)
        return Document(
            publisher,
            title,
            f"Health_Government_Order_{filename_slug(title_from_url(url, strip_timestamp=False))}.pdf",
            url,
        )

    if publisher == "Education - GR":
        if not path.startswith("/nfsshare/website_document/gr_uploads/") or not path.endswith(".pdf"):
            return None
        title = title_from_url(url, "Government Resolution")
        return Document(publisher, title, f"Education_GR_{filename_slug(title_from_url(url))}.pdf", url)

    if publisher == "Tax - profession tax notifications":
        if not path.startswith("/public/uploads/mvatservices/") or not path.endswith(".pdf"):
            return None
        title = title_from_url(url)
        if not title:
            title = "Profession Tax Notification"
        return Document(
            publisher,
            title,
            f"Tax_Profession_Tax_{filename_slug(title)}.pdf",
            url,
        )

    if publisher in {"Labour - Acts and Rules", "Labour - notifications"}:
        if parsed.scheme != "https" or not path.endswith(".pdf"):
            return None
        title = title_from_url(url, "Labour Document")
        return Document(
            publisher,
            title,
            f"Labour_{filename_slug(title)}.pdf",
            url,
        )

    return None


def discover_documents(publisher: str, client: requests.Session) -> Iterator[Document]:
    """Read the publisher's live listing in the order it publishes the links."""
    page = PUBLISHER_PAGES[publisher]
    domain = urlsplit(page).hostname.removeprefix("www.").removeprefix("web.")
    seen_documents = set()
    seen_filenames = set()

    # shortcut: first listing page only, add paging when you need older documents
    with client.get(page, headers=REQUEST_HEADERS, timeout=(20, 90)) as response:
        response.raise_for_status()
        links = PublisherLinks(response.text).links

    for href in links:
        url = urljoin(page, href).split("#", 1)[0]
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        allowed_host = (host == domain or host.endswith("." + domain))
        if publisher == "Health - government orders":
            allowed_host = True
        if parsed.scheme != "https" or not allowed_host or url in seen_documents:
            continue
        document = document_from_link(publisher, url)
        if document:
            seen_documents.add(url)
            if document.filename not in seen_filenames:
                seen_filenames.add(document.filename)
                yield document


def discover_scheme_document(scheme: str) -> Document:
    """Create one validated HTML-page document for a scheme source."""
    title = scheme.removeprefix("Schemes - ")
    return Document(
        publisher=scheme,
        title=title,
        filename=f"Scheme_{filename_slug(title)}.html",
        url=SCHEME_PAGES[scheme],
        html_marker=SCHEME_MARKERS[scheme],
    )


def discover_direct_documents() -> Iterator[Document]:
    """Yield explicitly configured direct PDF sources."""
    for publisher, url in DIRECT_DOCUMENT_URLS.items():
        yield Document(
            publisher=publisher,
            title="Namo Shetkari Mahasanman Nidhi Government Resolution",
            filename="Farmers_Namo_Shetkari_Government_Resolution.pdf",
            url=url,
        )


def normalized_html_text(value: str) -> str:
    text = re.sub(r"<[^>]*>", " ", unescape(value)).casefold()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def matches_document(path: Path, document: Document, size: int) -> bool:
    with path.open("rb") as file:
        if document.html_marker:
            head = file.read(256 * 1024).decode("utf-8", errors="ignore")
            return "<html" in head.lower() and normalized_html_text(document.html_marker) in normalized_html_text(head)
        if file.read(5) != b"%PDF-":
            return False
        file.seek(max(0, size - 4096))
        return b"%%EOF" in file.read()


def download_file(document: Document, client: requests.Session, directory: Path = BASE_DIR) -> DownloadResult:
    destination = directory / document.filename
    temporary = None
    try:
        if destination.is_file():
            size = destination.stat().st_size
            if matches_document(destination, document, size):
                return DownloadResult("Already saved")

        directory.mkdir(parents=True, exist_ok=True)
        with client.get(document.url, headers=REQUEST_HEADERS, timeout=(10, 45), stream=True) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length", "")
            unencoded = response.headers.get("Content-Encoding", "identity").lower() == "identity"
            expected_size = int(content_length) if unencoded and content_length.isdecimal() else None
            if expected_size is not None and expected_size > MAX_DOCUMENT_BYTES:
                raise ValueError(f"File exceeds the {MAX_DOCUMENT_BYTES // MIB} MiB download limit.")

            size = 0
            with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as file:
                temporary = Path(file.name)
                for chunk in response.iter_content(MIB):
                    size += len(chunk)
                    if size > MAX_DOCUMENT_BYTES:
                        raise ValueError(f"File exceeds the {MAX_DOCUMENT_BYTES // MIB} MiB download limit.")
                    file.write(chunk)

        if expected_size is not None and size != expected_size:
            raise ValueError("The server ended the download before sending the full file.")
        if not matches_document(temporary, document, size):
            raise ValueError(f"The source returned an unexpected or incomplete {document.file_type} document.")

        temporary.replace(destination)
        temporary = None
        return DownloadResult("Downloaded")
    except requests.HTTPError as error:
        detail = f"The publisher returned HTTP {error.response.status_code}."
    except requests.Timeout:
        detail = "The publisher took too long to respond."
    except requests.RequestException:
        detail = "The publisher connection was interrupted."
    except (OSError, ValueError) as error:
        detail = str(error)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return DownloadResult("Failed", detail=detail)


def main() -> None:
    from itertools import islice

    with requests.Session() as client:
        # Publisher listings: Health, Education, Tax and Labour.
        for publisher in PUBLISHER_PAGES:
            try:
                documents = islice(discover_documents(publisher, client), DEFAULT_COUNT)
                found = False
                for document in documents:
                    found = True
                    result = download_file(document, client)
                    print(f"{result.status}: {document.filename} {result.detail}".rstrip())
                if not found:
                    print(f"No matching PDF links found: {publisher}")
            except requests.RequestException as error:
                print(f"Could not open {publisher}: {error}")

        # Scheme pages: validate downloaded HTML using their marker phrases.
        for scheme in SCHEME_PAGES:
            try:
                document = discover_scheme_document(scheme)
                result = download_file(document, client)
                print(f"{result.status}: {document.filename} {result.detail}".rstrip())
            except requests.RequestException as error:
                print(f"Could not open {scheme}: {error}")

        # Direct PDF sources, such as the Namo Shetkari GR.
        for document in discover_direct_documents():
            result = download_file(document, client)
            print(f"{result.status}: {document.filename} {result.detail}".rstrip())


if __name__ == "__main__":
    main()
