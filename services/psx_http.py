"""HTTP access to the public PSX data portal that survives its multi-node setup.

dps.psx.com.pk is served by several nodes behind a rotating DNS record. Some nodes answer 404 for every DATA route
(/timeseries/..., /market-watch, /historical) while still serving ordinary pages with 200, so a plain request is a coin
flip. We therefore try each candidate node IP (DNS answers + remembered node + known seeds), keep the one that works,
and still validate TLS against the real hostname. Requests are throttled and we stand down on 429/503.
"""
import socket
import threading
import time

import requests
from requests.adapters import HTTPAdapter

from .data_cleaning import DataError

HOST = "dps.psx.com.pk"
SEED_NODES = ["52.128.23.16", "52.128.23.6"]          # known nodes (may change); DNS answers are tried first
UA = "Mozilla/5.0 (compatible; ScenarioSim academic project)"
MIN_INTERVAL = 0.25                                  # seconds between requests (shared by all threads)
_lock = threading.Lock()
_state = {"last": 0.0, "pinned": None, "cooldown": {"data": 0.0, "page": 0.0}}
FAIL_COOLDOWN = 120                                  # seconds to stop retrying a route class after every node failed


class _HostAdapter(HTTPAdapter):
    """Connect to an IP but validate the certificate and send SNI for the real hostname."""
    def init_poolmanager(self, connections, maxsize, block=False, **kw):
        kw["server_hostname"] = HOST
        kw["assert_hostname"] = HOST
        super().init_poolmanager(connections, maxsize, block=block, **kw)


def candidates():
    ips = [_state["pinned"]] if _state["pinned"] else []
    try:
        ips += [a[4][0] for a in socket.getaddrinfo(HOST, 443, socket.AF_INET, socket.SOCK_STREAM)]
    except OSError:
        pass
    ips += SEED_NODES
    seen, out = set(), []
    for ip in ips:
        if ip and ip not in seen:
            seen.add(ip)
            out.append(ip)
    return out


def _throttle():
    with _lock:
        wait = MIN_INTERVAL - (time.time() - _state["last"])
        if wait > 0:
            time.sleep(wait)
        _state["last"] = time.time()


def _send(method, ip, path, data=None, timeout=15):
    s = requests.Session()
    s.mount("https://", _HostAdapter())
    return s.request(method, f"https://{ip}{path}", data=data, timeout=timeout,
                     headers={"Host": HOST, "User-Agent": UA, "Accept": "application/json, text/html, */*", "Accept-Language": "en",
                              "X-Requested-With": "XMLHttpRequest", "Referer": f"https://{HOST}/"})


def _klass(path):
    return "page" if path.startswith("/company/") else "data"


def request(method, path, data=None, timeout=15):
    """Return a successful requests.Response from the first node that serves `path`.
    Data routes (timeseries, market-watch, historical) and ordinary pages (/company/...) are tracked separately,
    so trouble on the data routes never blocks the company page."""
    k = _klass(path)
    left = _state["cooldown"][k] - time.time()
    if left > 0:
        raise DataError(f"PSX portal {k} routes are unavailable right now; not retrying for {int(left)} s.")
    errors = []
    for ip in candidates()[:6]:
        _throttle()
        try:
            r = _send(method, ip, path, data, timeout)
        except requests.RequestException as e:
            errors.append(f"{ip}: {type(e).__name__}")
            continue
        if r.status_code == 429:
            _state["cooldown"][k] = time.time() + float(r.headers.get("Retry-After", 300) or 300)
            raise DataError("PSX portal asked us to slow down (HTTP 429); pausing these requests for a few minutes.")
        if r.status_code >= 400:
            errors.append(f"{ip}: HTTP {r.status_code}")
            if ip == _state["pinned"]:
                _state["pinned"] = None
            continue
        _state["pinned"] = ip
        return r
    _state["cooldown"][k] = time.time() + FAIL_COOLDOWN
    raise DataError(f"PSX portal route {path} unavailable on every node ({'; '.join(errors) or 'no nodes'}).")


def get(path, **kw):
    return request("GET", path, **kw)


def post(path, data, **kw):
    return request("POST", path, data=data, **kw)
