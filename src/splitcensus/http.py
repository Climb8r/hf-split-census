"""Polite HTTP client with exponential backoff on 429/5xx."""
from __future__ import annotations
import random, time, logging
import httpx

log = logging.getLogger(__name__)
UA = "splitcensus/0.1 (research census of HF dataset splits; contact via GitHub Climb8r)"

class Client:
    def __init__(self, timeout: float = 60.0, max_retries: int = 8, base_delay: float = 2.0):
        self.c = httpx.Client(timeout=timeout, headers={"User-Agent": UA}, follow_redirects=True)
        self.max_retries, self.base_delay = max_retries, base_delay
        self.n_429 = 0
        self.n_requests = 0

    def get(self, url: str, **kw) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            self.n_requests += 1
            try:
                r = self.c.get(url, **kw)
            except (httpx.TransportError,) as e:
                if attempt == self.max_retries:
                    raise
                time.sleep(self.base_delay * 2 ** attempt * (0.5 + random.random()))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                if r.status_code == 429:
                    self.n_429 += 1
                if attempt == self.max_retries:
                    return r
                ra = r.headers.get("retry-after")
                delay = float(ra) if ra and ra.replace(".", "", 1).isdigit() else self.base_delay * 2 ** attempt
                delay = min(delay, 300) * (0.75 + 0.5 * random.random())
                log.warning("HTTP %s on %s; sleeping %.1fs", r.status_code, url, delay)
                time.sleep(delay)
                continue
            return r
        return r
