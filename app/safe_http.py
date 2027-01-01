"""Downloads web pages for the agents without letting them reach anything private (SSRF protection).

The address comes from a language model, which can be steered by text on a web page. So every address, and every redirect, must
be a public one: not this computer, the local network or a cloud provider's metadata service.
"""
from __future__ import annotations

import ipaddress
import socket
from urllib.request import getproxies, proxy_bypass

import httpx

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
# IPv6 ranges that carry an IPv4 address inside, which could be a private one
_TUNNELS = [ipaddress.ip_network(n) for n in ("64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32")]


class Blocked(ValueError):
    """The address may not be opened."""


def is_public(ip: str) -> bool:
    a = ipaddress.ip_address(ip.split("%")[0])
    a = getattr(a, "ipv4_mapped", None) or a
    return a.is_global and not a.is_multicast and not any(a.version == n.version and a in n for n in _TUNNELS)


def _resolve(host: str, port: int) -> list[str]:
    return list(dict.fromkeys(str(x[4][0]) for x in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))


def _uses_proxy(url: httpx.URL) -> bool:
    proxies = getproxies()
    return bool(proxies.get(url.scheme) or proxies.get("all")) and not proxy_bypass(url.host)


def check_url(url: httpx.URL) -> str | None:
    """The public IP to connect to, or None when a proxy makes the connection. Raises Blocked."""
    if url.scheme not in ("http", "https") or not url.host:
        raise Blocked("only http and https addresses can be opened")
    if url.userinfo:
        raise Blocked("addresses with a user name or password are not opened")
    port = url.port or (443 if url.scheme == "https" else 80)
    if port not in (80, 443):
        raise Blocked(f"port {port} is not opened, only the normal web ports")
    try:
        ips = _resolve(url.host, port)
    except OSError as e:
        if _uses_proxy(url) and "." in url.host and not url.host.lower().endswith((".local", ".internal", ".localhost")):
            return None  # this machine has no DNS of its own: the proxy resolves and filters public names
        raise Blocked(f"{url.host} was not found") from e
    if not ips or not all(is_public(ip) for ip in ips):
        raise Blocked(f"{url.host} is a private or local address")
    return None if _uses_proxy(url) else ips[0]


def get_text(url: str, headers: dict | None = None, timeout: float = 20, transport: httpx.BaseTransport | None = None) -> str:
    """The page's text, at most MAX_BYTES of it."""
    current = httpx.URL(url.strip())
    with httpx.Client(timeout=timeout, follow_redirects=False, transport=transport) as client:
        for _ in range(MAX_REDIRECTS + 1):
            ip = check_url(current)
            # Connect to the address that was just checked. Looking the name up again could give another answer (DNS rebinding).
            target = current.copy_with(host=ip) if ip else current
            request = client.build_request("GET", target, headers={**(headers or {}), "Host": current.netloc.decode()},
                                           extensions={"timeout": httpx.Timeout(timeout).as_dict(), "sni_hostname": current.host})
            response = client.send(request, stream=True)
            try:
                if response.is_redirect:
                    current = current.join(response.headers["location"])
                    continue
                kind = response.headers.get("content-type", "text/html").lower()
                if not any(k in kind for k in ("text/", "json", "xml")):
                    raise Blocked(f"the page is not text ({kind.split(';')[0]})")
                body = b""
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) >= MAX_BYTES:
                        break
                return body[:MAX_BYTES].decode(response.charset_encoding or "utf-8", errors="replace")
            finally:
                response.close()
    raise Blocked("too many redirects")
