"""
Pulls genuinely current content for the wire ticker from two real feeds, so
the "live news" on screen is actually live rather than a fixed replay of the
training set - and refreshes continuously, well inside a single day.

  - BBC News: current headlines, generally legitimate reporting.
  - Snopes: titles of claims currently being fact-checked. Snopes' own RSS
    does not expose the actual verdict (true/false/mixture) in the feed, so
    these are NOT labelled "fake" here - that would be asserting a rating
    we don't actually have. Instead they're run through the trained
    classifier just like the BBC headlines, and shown with the model's own
    verdict. Both streams get the same honest treatment: a real source, and
    what our model - not Snopes, not us - makes of it.

Deliberately dependency-free (stdlib urllib + xml only) - this runs on every
cold start of a serverless deployment, and a heavier feed-parsing library
would only add import time for something this small. Every failure mode
(network down, feed unreachable, malformed XML, slow response) degrades
gracefully - a flaky feed can never break the page, and losing one of the
two sources still leaves the other.
"""

from __future__ import annotations

import random
import time
import urllib.request
import xml.etree.ElementTree as ET

FEEDS = (
    ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
    ("Snopes", "https://www.snopes.com/feed/"),
)
FETCH_TIMEOUT = 4  # seconds - the ticker must never hang the page on a slow feed
CACHE_TTL = 300  # seconds; refreshed several times an hour, comfortably beats "daily"

_cache: dict = {"items": [], "fetched_at": 0.0}


def _fetch_feed(source: str, url: str, per_feed_limit: int) -> list[dict]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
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
                "source": source,
                "link": link,
                "published": published,
            }
        )
        if len(items) >= per_feed_limit:
            break
    return items


def fetch_live_headlines(limit: int = 8) -> list[dict]:
    """Returns up to `limit` current items, mixed from both feeds and shuffled."""
    now = time.time()
    if _cache["items"] and now - _cache["fetched_at"] < CACHE_TTL:
        return _cache["items"][:limit]

    per_feed_limit = max(limit, 8)
    combined: list[dict] = []
    for source, url in FEEDS:
        try:
            combined.extend(_fetch_feed(source, url, per_feed_limit))
        except Exception:
            # One feed being down (network, timeout, malformed XML) should
            # never take the other one - or the whole ticker - down with it.
            continue

    if combined:
        random.shuffle(combined)
        _cache["items"] = combined
        _cache["fetched_at"] = now
        return combined[:limit]

    # Both feeds failed this round: fall back to whatever was cached before,
    # stale is still better than an empty ticker.
    return _cache["items"][:limit]
