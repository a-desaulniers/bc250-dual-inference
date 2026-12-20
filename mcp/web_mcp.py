#!/usr/bin/env python3
"""Web MCP server: academic paper search (OpenAlex), ranked web search (Tavily, ddgs fallback) and page/PDF reading.

Tavily API key: TAVILY_API_KEY environment variable, or the file ~/.config/web-mcp/tavily.key.
Tunables (environment variables): WEB_MCP_COMMUNITY_QUERY, WEB_MCP_BACKENDS, WEB_MCP_TIMEOUT,
WEB_MCP_MAX_BYTES, WEB_MCP_MAX_CHARS.
"""
import io
import ipaddress
import json
import os
import re
import socket
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import primp
import pypdf
import trafilatura
from ddgs import DDGS
from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware

TAVILY_KEY_FILE = os.path.expanduser("~/.config/web-mcp/tavily.key")
# The extra Q&A/Reddit query costs one more Tavily credit per web_search; set to 0 to turn it off.
COMMUNITY_QUERY = os.environ.get("WEB_MCP_COMMUNITY_QUERY", "1") != "0"
# Fallback when Tavily has no key or fails: ddgs engines tried in order until one returns results.
# ddgs 9.16 disables bing, google and yandex; naming them makes it pick engines at random.
BACKENDS = [b.strip() for b in os.environ.get("WEB_MCP_BACKENDS", "yahoo,duckduckgo,brave,mojeek,startpage").split(",") if b.strip()]
TIMEOUT = float(os.environ.get("WEB_MCP_TIMEOUT", "15"))
MAX_BYTES = int(os.environ.get("WEB_MCP_MAX_BYTES", str(20 * 1024 * 1024)))
MAX_CHARS = int(os.environ.get("WEB_MCP_MAX_CHARS", "8000"))
MAX_REDIRECTS = 5
MAX_PDF_PAGES = 100

# Source tiers for ranking web results, best first. A domain also matches its subdomains.
# Results from domains not listed here rank after every tier.
SOURCE_TIERS = [
    ("paper", [
        "arxiv.org", "doi.org", "ieeexplore.ieee.org", "dl.acm.org", "link.springer.com",
        "sciencedirect.com", "nature.com", "science.org", "ncbi.nlm.nih.gov", "semanticscholar.org",
        "openreview.net", "aclanthology.org", "proceedings.neurips.cc", "proceedings.mlr.press",
        "jmlr.org", "iopscience.iop.org", "pubs.acs.org", "pubs.aip.org", "onlinelibrary.wiley.com",
        "tandfonline.com", "jstor.org", "plos.org", "frontiersin.org", "mdpi.com", "researchgate.net",
        "openalex.org", "biorxiv.org", "medrxiv.org", "ssrn.com", "hal.science", "osti.gov",
    ]),
    ("official", [
        # semiconductor and passive component manufacturers (datasheets, app notes, vendor forums)
        "ti.com", "analog.com", "st.com", "infineon.com", "onsemi.com", "nxp.com", "microchip.com",
        "renesas.com", "rohm.com", "vishay.com", "nexperia.com", "diodes.com", "monolithicpower.com",
        "toshiba.semicon-storage.com", "wolfspeed.com", "epc-co.com", "navitassemi.com", "power.com",
        "silabs.com", "nordicsemi.com", "espressif.com", "murata.com", "tdk.com", "kemet.com",
        "wurth-elektronik.com", "we-online.com", "coilcraft.com", "littelfuse.com", "bourns.com",
        "xilinx.com", "amd.com", "intel.com", "nvidia.com", "arm.com", "raspberrypi.com",
        # distributors (part specs and datasheet copies)
        "digikey.com", "mouser.com", "farnell.com", "newark.com",
        # standards bodies and government labs
        "standards.ieee.org", "iec.ch", "iso.org", "nist.gov", "nema.org", "ul.com",
        # official software documentation
        "docs.python.org", "python.org", "numpy.org", "scipy.org", "sympy.org", "matplotlib.org",
        "pandas.pydata.org", "pytorch.org", "kernel.org", "gnu.org", "developer.mozilla.org",
        "learn.microsoft.com", "docs.rust-lang.org", "cppreference.com", "llvm.org", "docs.docker.com",
        "kicad.org", "github.com",
    ]),
    ("Q&A", [
        "stackoverflow.com", "stackexchange.com", "superuser.com", "serverfault.com",
        "askubuntu.com", "mathoverflow.net", "eevblog.com",
    ]),
    ("reference", [
        "wikipedia.org", "allaboutcircuits.com", "electronics-tutorials.ws", "edn.com",
        "electronicdesign.com", "eetimes.com", "planetanalog.com",
    ]),
    ("reddit", ["reddit.com"]),
]
# Sites for the extra site-restricted query that web_search runs next to the plain one.
COMMUNITY_SITES = ["stackoverflow.com", "stackexchange.com", "superuser.com", "serverfault.com",
                   "askubuntu.com", "mathoverflow.net", "eevblog.com", "reddit.com"]
# Low-quality or login-walled sites, never returned.
EXCLUDED_SITES = ["pinterest.com", "quora.com", "facebook.com", "instagram.com", "tiktok.com"]


def _tier(url):
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if any(host == d or host.endswith("." + d) for d in EXCLUDED_SITES):
        return len(SOURCE_TIERS) + 1, "excluded"
    for rank, (label, domains) in enumerate(SOURCE_TIERS):
        if any(host == d or host.endswith("." + d) for d in domains):
            return rank, label
    return len(SOURCE_TIERS), "web"


mcp = FastMCP("Web")

# llama-server adds its own keys (conversation_id, cwd, ...) to the arguments of every tool call.
# FastMCP rejects unknown arguments, so remove them before validation.
_SERVER_KEYS = {"conversation_id", "cwd", "runtime", "resp_type"}


class _StripServerKeys(Middleware):
    async def on_call_tool(self, context, call_next):
        args = context.message.arguments or {}
        if _SERVER_KEYS & args.keys():
            clean = {k: v for k, v in args.items() if k not in _SERVER_KEYS}
            context = context.copy(message=context.message.model_copy(update={"arguments": clean}))
        return await call_next(context)


mcp.add_middleware(_StripServerKeys())

# ----------------------------------------------------------------------------- http


def _check_public(url):
    """Refuse non-http(s) URLs and hosts that resolve to local, private or reserved addresses."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only http:// and https:// URLs are supported")
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
    except socket.gaierror as e:
        raise ValueError(f"cannot resolve host {parts.hostname!r}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global:
            raise ValueError(f"refusing to fetch {parts.hostname!r}: it is a local or private address")


def _get(url):
    client = primp.Client(impersonate="chrome_146", follow_redirects=False, timeout=TIMEOUT)
    for _ in range(MAX_REDIRECTS + 1):
        _check_public(url)
        resp = client.get(url)
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("location")
            if not location:
                break
            url = urllib.parse.urljoin(url, location)
            continue
        return url, resp
    raise ValueError(f"too many redirects (more than {MAX_REDIRECTS})")

# ----------------------------------------------------------------------------- papers


def _abstract(inverted):
    if not inverted:
        return ""
    words = sorted((pos, word) for word, positions in inverted.items() for pos in positions)
    return " ".join(word for _, word in words)


@mcp.tool
def search_papers(query: str, max_results: int = 6, year_from: int = 0, sort: str = "relevance") -> str:
    """Search academic papers (journals, conferences, arXiv preprints, theses) via OpenAlex.

    Prefer this over web_search for technical, scientific or engineering questions: papers are the
    most reliable sources. Returns title, year, venue, citation count, authors, abstract, and a link;
    'Free PDF' links can be read with fetch_page.

    query: topic keywords, e.g. 'GaN half-bridge gate driver dead time' (keywords work better than questions).
    max_results: 1-10 (default 6).
    year_from: only papers published in or after this year, e.g. 2020 (default 0: any year).
    sort: 'relevance' (default) or 'citations' (most cited first, good for foundational papers).
    """
    max_results = max(1, min(int(max_results), 10))
    params = {
        "search": query,
        "per_page": str(max_results),
        "select": "title,publication_year,doi,cited_by_count,primary_location,open_access,"
                  "abstract_inverted_index,authorships,type,id",
    }
    if int(year_from) > 0:
        params["filter"] = f"from_publication_date:{int(year_from)}-01-01"
    if sort == "citations":
        params["sort"] = "cited_by_count:desc"
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    try:
        _, resp = _get(url)
        data = json.loads(resp.text)
    except (ValueError, primp.PrimpError) as e:
        return f"Error: paper search failed ({type(e).__name__}: {e}). Try web_search instead."

    works = data.get("results") or []
    if not works:
        return f"No papers found for {query!r}. Try broader or different keywords."
    lines = []
    for i, w in enumerate(works, 1):
        loc = w.get("primary_location") or {}
        venue = (loc.get("source") or {}).get("display_name") or ""
        authors = [a["author"]["display_name"] for a in (w.get("authorships") or []) if a.get("author")]
        author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        link = w.get("doi") or loc.get("landing_page_url") or w.get("id") or ""
        pdf = (w.get("open_access") or {}).get("oa_url") or ""
        abstract = _abstract(w.get("abstract_inverted_index"))
        if len(abstract) > 700:
            abstract = abstract[:700].rsplit(" ", 1)[0] + " ..."
        head = f"[{i}] {w.get('title') or '(untitled)'} ({w.get('publication_year') or '?'})"
        meta = " | ".join(x for x in (venue, f"{w.get('cited_by_count', 0)} citations", w.get("type") or "") if x)
        entry = [head, f"    {meta}"]
        if author_str:
            entry.append(f"    Authors: {author_str}")
        entry.append(f"    Link: {link}")
        if pdf:
            entry.append(f"    Free PDF: {pdf}")
        if abstract:
            entry.append(f"    Abstract: {abstract}")
        lines.append("\n".join(entry))
    return "\n\n".join(lines)

# ----------------------------------------------------------------------------- web search

_TIME_RANGE = {"d": "day", "w": "week", "m": "month", "y": "year"}


@mcp.tool
def web_search(query: str, max_results: int = 8, timelimit: str = "") -> str:
    """Search the web. Results are ranked by source quality and labelled: [paper] academic papers,
    [official] manufacturer datasheets/app notes, standards and official documentation, [Q&A] Stack
    Overflow/Stack Exchange/EEVblog, [reference] Wikipedia and engineering publications, [reddit],
    then [web] for everything else.

    Snippets are often incomplete or out of date: call fetch_page on the most relevant URLs to read
    the actual page before relying on a fact. For scientific or engineering topics, also use
    search_papers. To search one site only, add e.g. 'site:ti.com' to the query.

    query: search terms, e.g. 'TPS54331 datasheet efficiency' (keywords work better than questions).
    max_results: 1-10 (default 8).
    timelimit: restrict to recent results: 'd' (day), 'w' (week), 'm' (month), 'y' (year), or '' for any time.
    """
    max_results = max(1, min(int(max_results), 10))
    timelimit = timelimit if timelimit in _TIME_RANGE else None
    pool = max(20, 3 * max_results)
    # Engines seldom return Q&A or Reddit pages for a plain query, so also run a query restricted to those sites.
    searches = [(query, None)]
    if COMMUNITY_QUERY and "site:" not in query:
        searches.append((query, COMMUNITY_SITES))
    with ThreadPoolExecutor(max_workers=len(searches)) as ex:
        outcomes = list(ex.map(lambda s: _search(s[0], pool, timelimit, s[1]), searches))

    merged, seen, errors = [], set(), []
    for results, errs in outcomes:
        errors += errs
        for r in results:
            href, title = r.get("href", ""), (r.get("title") or "").strip()
            # very long titles are several results that the engine scraped as one
            keys = {_page_key(href), _title_key(href, title)}
            if not href or keys & seen or len(title) > 200 or _tier(href)[1] == "excluded":
                continue
            seen |= keys
            merged.append(r)
    if not merged:
        why = f" Search errors: {'; '.join(errors)}." if errors else ""
        return f"No results for {query!r}.{why} Try different search terms."

    # sorted() is stable: inside a tier, the search engine's own order is kept.
    ranked = sorted(merged, key=lambda r: _tier(r["href"])[0])
    lines = []
    for i, r in enumerate(ranked[:max_results], 1):
        body = " ".join((r.get("body") or "").split())
        if len(body) > 400:
            body = body[:400].rsplit(" ", 1)[0] + " ..."
        lines.append(f"[{i}] [{_tier(r['href'])[1]}] {r['title'].strip()}\n    {r['href']}\n    {body}")
    return "\n\n".join(lines)


def _page_key(url):
    """Key that is the same for URL variants of one page (fragment, tracking parameters, Stack Exchange feeds and sort options)."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower().removeprefix("www.")
    path = parts.path.rstrip("/")
    if m := re.match(r"/(?:questions|q|feeds/question)/(\d+)", path):
        return f"{host}/q/{m.group(1)}"
    query = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    return host + path + ("?" + urllib.parse.urlencode(sorted(query)) if query else "")


def _title_key(url, title):
    """Same site and same title: Stack Exchange answer links (/a/<id>) carry the title of their question."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower().removeprefix("www.")
    t = re.sub(r"\s*[-|]\s*[^-|]*(stack exchange|stack overflow)\s*$", "", title.strip().lower())
    t = t.rsplit(" - ", 1)[-1] if host.endswith(("stackexchange.com", "stackoverflow.com")) else t
    return f"{host}#title:{' '.join(t.split())}"


def _search(query, n, timelimit, sites=None):
    """Search with Tavily; use ddgs only if Tavily has no key or fails. Returns (results, errors)."""
    results, err = _tavily(query, n, timelimit, sites)
    if err is None:
        return results, []
    if sites:
        query = f"{query} ({' OR '.join('site:' + d for d in sites)})"
    fallback, errs = _ddgs(query, n, timelimit)
    return fallback, [err] + errs


def _tavily_key():
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key and os.path.exists(TAVILY_KEY_FILE):
        with open(TAVILY_KEY_FILE) as f:
            key = f.read().strip()
    return key


def _tavily(query, n, timelimit, sites=None):
    """Returns (results, error); results use the ddgs field names title, href and body."""
    key = _tavily_key()
    if not key:
        return [], "tavily: no API key"
    body = {"query": query, "max_results": min(n, 20), "search_depth": "basic", "exclude_domains": EXCLUDED_SITES}
    if sites:
        body["include_domains"] = sites
    if timelimit:
        body["time_range"] = _TIME_RANGE[timelimit]
    try:
        resp = primp.Client(timeout=TIMEOUT).post("https://api.tavily.com/search", json=body, auth_bearer=key)
    except primp.PrimpError as e:
        return [], f"tavily: {type(e).__name__}"
    try:
        data = json.loads(resp.text)
    except ValueError:
        data = {}
    if resp.status_code != 200:
        detail = data.get("detail") if isinstance(data, dict) else None
        if isinstance(detail, dict):
            detail = detail.get("error")
        return [], f"tavily: HTTP {resp.status_code}" + (f" ({str(detail)[:150]})" if detail else "")
    return [{"title": r.get("title") or "", "href": r.get("url") or "", "body": r.get("content") or ""}
            for r in data.get("results") or []], None


def _ddgs(query, n, timelimit):
    errors = []
    for backend in BACKENDS:
        try:
            results = DDGS(timeout=int(TIMEOUT)).text(query, max_results=n, timelimit=timelimit, backend=backend)
        except Exception as e:  # noqa: BLE001 - try the next engine
            errors.append(f"{backend}: {type(e).__name__}")
            continue
        if results:
            return results, []
    return [], errors


# ----------------------------------------------------------------------------- fetch


def _pdf_text(raw):
    reader = pypdf.PdfReader(io.BytesIO(raw))
    pages = []
    for n, page in enumerate(reader.pages[:MAX_PDF_PAGES], 1):
        pages.append(f"--- page {n} ---\n{page.extract_text() or ''}")
    title = ""
    try:
        title = (reader.metadata.title or "") if reader.metadata else ""
    except Exception:  # noqa: BLE001
        pass
    note = f"\n\n[PDF has {len(reader.pages)} pages; only the first {MAX_PDF_PAGES} were read.]" if len(reader.pages) > MAX_PDF_PAGES else ""
    return "\n\n".join(pages) + note, title


@mcp.tool
def fetch_page(url: str, start: int = 0) -> str:
    """Fetch a web page or PDF and return its main text (web pages as markdown, with menus, ads and
    boilerplate removed; PDFs such as papers and datasheets as plain text with page markers).

    Long documents are returned in parts: if the result ends with a note giving a 'start' value,
    call again with that start to read the next part.

    url: full http(s) URL, usually one from web_search or search_papers.
    start: character offset to read from (default 0).
    """
    try:
        final_url, resp = _get(url)
    except ValueError as e:
        return f"Error: {e}"
    except primp.TimeoutError:
        return f"Error: {url} did not respond within {TIMEOUT:g}s."
    except primp.PrimpError as e:
        return f"Error fetching {url}: {type(e).__name__}: {e}"

    if resp.status_code >= 400:
        return f"Error: {final_url} returned HTTP {resp.status_code}."
    ctype = (resp.headers.get("content-type") or "").lower()
    raw = resp.content
    if len(raw) > MAX_BYTES:
        return f"Error: document is larger than {MAX_BYTES // (1024 * 1024)} MB."

    if "pdf" in ctype or raw[:5] == b"%PDF-":
        try:
            text, title = _pdf_text(raw)
        except Exception as e:  # noqa: BLE001
            return f"Error: could not read PDF ({type(e).__name__}: {e})."
    elif "html" in ctype or not ctype:
        html = raw.decode(errors="replace")
        text = trafilatura.extract(html, url=final_url, output_format="markdown", include_links=False,
                                   include_tables=True, favor_recall=True)
        if not text:
            try:
                text = resp.text_markdown
            except Exception:  # noqa: BLE001
                text = ""
        meta = trafilatura.extract_metadata(html)
        title = (meta.title if meta else None) or ""
    elif ctype.startswith("text/") or "json" in ctype or "xml" in ctype:
        text, title = raw.decode(errors="replace"), ""
    else:
        return f"Error: unsupported content type {ctype!r}."

    text = (text or "").strip()
    if not text:
        return f"Error: no readable text found at {final_url} (the page may need JavaScript, or the PDF may be scanned images)."

    start = max(0, int(start))
    part = text[start:start + MAX_CHARS]
    header = f"# {title}\nSource: {final_url}\n\n" if title else f"Source: {final_url}\n\n"
    end = start + len(part)
    footer = (f"\n\n[Showing characters {start}-{end} of {len(text)}. Call fetch_page again with start={end} to continue.]"
              if end < len(text) else "")
    return header + part + footer


if __name__ == "__main__":
    mcp.run(show_banner=False)
