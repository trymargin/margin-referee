"""Is this host safe for a server to call? One check, shared by every place Margin's servers
make a request to an address a customer typed (a model endpoint, a webhook, an eval-tool host).

⛔ ``is_global`` alone is not the answer. NAT64 and 6to4 embed an IPv4 address inside an address
Python calls global, and the embedded one can be private. CGNAT (100.64.0.0/10) and the IETF
protocol block are not "private" by the older ``is_private`` rules, and cloud metadata sits in some
of those ranges. So the networks below are refused whatever ``is_global`` says, which also keeps
the answer the same across the Python versions whose range tables differ.

⛔ A resolver can hang, and ``getaddrinfo`` has no timeout, so the lookup runs in a thread and a
slow answer is "does not resolve". The caller connects to the ONE address returned here and never
resolves the name again: two lookups is the DNS-rebinding hole.
"""
from __future__ import annotations

import concurrent.futures as cf
import ipaddress
import socket
from typing import Optional

#: Ranges that can reach an internal host although ``is_global`` may call them public.
_BLOCKED = tuple(ipaddress.ip_network(n) for n in (
    "100.64.0.0/10",    # carrier-grade NAT (some cloud metadata endpoints live here)
    "192.0.0.0/24",     # IETF protocol assignments
    "198.18.0.0/15",    # benchmarking
    "::ffff:0:0/96",    # IPv4-mapped IPv6: the same host as its IPv4 form
    "64:ff9b::/96",     # NAT64: embeds an IPv4 address
    "64:ff9b:1::/48",   # local-use NAT64
    "2002::/16",        # 6to4: embeds an IPv4 address
    "2001::/32",        # Teredo: embeds an IPv4 address
    "fec0::/10",        # deprecated site-local
    "100::/64",         # discard-only
))
#: A resolver slower than this is treated as unresolvable.
DNS_TIMEOUT_S = 2.0


def is_global(addr: str) -> bool:
    """Whether ``addr`` is a public unicast address that embeds no other address."""
    ip = ipaddress.ip_address(addr.split("%")[0])
    return ip.is_global and not ip.is_multicast and not any(
        ip in net for net in _BLOCKED if net.version == ip.version)


def addresses(host: str, port: int = 443) -> list:
    """Every address ``host`` resolves to, or ``OSError`` when it does not (or not in time)."""
    pool = cf.ThreadPoolExecutor(max_workers=1)
    try:
        infos = pool.submit(socket.getaddrinfo, host, port, proto=socket.IPPROTO_TCP).result(
            timeout=DNS_TIMEOUT_S)
    except cf.TimeoutError:
        raise OSError(f"{host} did not resolve in {DNS_TIMEOUT_S:.0f}s") from None
    finally:
        pool.shutdown(wait=False)
    return [info[4][0] for info in infos]


def resolve_public(host: str, port: int = 443) -> Optional[str]:
    """One address to connect to, if EVERY address ``host`` resolves to is public; else None."""
    try:
        addrs = addresses(host, port)
    except OSError:
        return None
    return addrs[0] if addrs and all(is_global(a) for a in addrs) else None
