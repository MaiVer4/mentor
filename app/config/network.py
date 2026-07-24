import socket
import logging

logger = logging.getLogger(__name__)


def force_ipv4_addresses() -> None:
    """Monkey-patches socket.getaddrinfo to filter out IPv6 addresses.
    
    This helps bypass connection issues in environments where IPv6 routing is
    misconfigured but the OS attempts to use it by default.
    """
    orig_getaddrinfo = socket.getaddrinfo

    def _getaddrinfo_ipv4(*args, **kwargs):
        responses = orig_getaddrinfo(*args, **kwargs)
        ipv4_res = [r for r in responses if r[0] == socket.AF_INET]
        return ipv4_res if ipv4_res else responses

    socket.getaddrinfo = _getaddrinfo_ipv4
    logger.info("Socket getaddrinfo monkey-patched to prefer IPv4.")
