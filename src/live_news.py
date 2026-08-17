"""
Pulls a handful of genuinely current headlines for the wire ticker, so the
"live news" on screen is actually live rather than a fixed replay of the
training set.

Deliberately dependency-free (stdlib urllib + xml only) - this runs on every
cold start of a serverless deployment, and a heavier feed-parsing library
would only add import time for something this small. Every failure mode
(network down, feed unreachable, malformed XML, slow response) falls back to
an empty list rather than raising, so a flaky feed can never break the page.
"""

from __future__ import annotations

import time
import urllib.request
import xml.etree.ElementTree as ET

FEED_URL = "https://feeds.bbci.co.uk/news/rss.xml"
FETCH_TIMEOUT = 4  # seconds - the ticker must never hang the page on a slow feed
CACHE_TTL = 600  # seconds; headlines don't need to be fresher than this

_cache: dict = {"items": [], "fetched_at": 0.0}


def fetch_live_headlines(limit: int = 8) -> list[dict]:
    """Returns up to `limit` current headlines as {title, text, source, link, published}."""
    now = time.time()
    if _cache["items"] and now - _cache["fetched_at"] < CACHE_TTL:
        return _cache["items"][:limit]

    try:
        request = urllib.request.Request(FEED_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT) as response:
            raw = response.read()
        root = ET.fromstring(raw)

        items = []
        for node in root.findall("./channel/item"):
            title = (node.findtext("title") or "").strip()
            description = (node.findtext("description") or "").strip()
            link = (node.findtext("link") or "").strip()
            published = (node.findtext("pubDate") or "").strip()
            if not title:
                continue
            items.append(
                {
                    "title": title[:200],
                    "text": f"{title} {description}".strip()[:2000],
                    "source": "BBC News",
                    "link": link,
                    "published": published,
                }
            )
            if len(items) >= max(limit, 12):
                break

        if items:
            _cache["items"] = items
            _cache["fetched_at"] = now
        return items[:limit]

    except Exception:
        # Network unreachable, feed down, malformed XML, timeout - any of these
        # just means "no live headlines this time", never a broken ticker.
        return _cache["items"][:limit]
