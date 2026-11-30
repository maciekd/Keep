"""The connections of one httpx client, which another thread can cut."""
import socket
import threading
import weakref

import httpx

from common.logging import trace


class CancellableConnection:
    """The connections of one httpx client, which another thread can cut.

    A killed request has to hang up, not stop listening: the provider works on a request, and
    bills it, for as long as its connection is open, and one dropped before the response
    starts is not processed at all (Anthropic, prod 2026-11-30: a request dropped 0.3 s and
    1 s after it was sent left no cache entry, one closed at its first event had written it).

    The thread that sent the request is blocked in a read on the socket, so the kill comes
    from another one, and only a shutdown of the socket ends that read: closing the client or
    the response from the other thread tells the server and leaves the reader blocked until
    its read timeout (macOS, same day). `cut()` shuts down every socket the client has open;
    the reader then ends with a transport error. Until `reset()` a new request is refused
    before it connects, so the SDK's own retry of the request that was cut never goes out.

    The sockets are learned through httpcore's `trace` extension, set on every request by the
    request hook: it is the one public place that hands out a connection before the response
    headers are in."""

    CONNECTED = ("connect_tcp.complete", "start_tls.complete")

    def __init__(self):
        self._lock = threading.Lock()
        self._streams = weakref.WeakSet()   # httpcore's network streams; a TLS one replaces its TCP one
        self.is_cut = False

    def event_hooks(self) -> dict:
        """The `event_hooks` of the httpx client whose connections these are."""
        return {"request": [self._on_request]}

    def reset(self):
        with self._lock:
            self.is_cut = False

    def cut(self) -> int:
        """Hangs up every open connection and returns how many there were."""
        with self._lock:
            self.is_cut = True
            streams = list(self._streams)
        return sum(self._shut_down(stream) for stream in streams)

    def _on_request(self, request: httpx.Request):
        if self.is_cut:
            trace("Request refused before it connects: its connection was cut")
            raise httpx.ConnectError("the request was cancelled", request=request)
        request.extensions["trace"] = self._on_network_event

    def _on_network_event(self, event: str, info: dict):
        if not event.endswith(self.CONNECTED):
            return
        stream = info["return_value"]
        with self._lock:
            self._streams.add(stream)
            cut = self.is_cut
        if cut:
            trace("A connection opened after the cut: hung up at once")
            self._shut_down(stream)

    @staticmethod
    def _shut_down(stream) -> bool:
        sock = stream.get_extra_info("socket")
        if sock is None:
            return False
        try:
            # The plain socket's shutdown, under TLS too: the reader's SSL object is left alone
            # and reads the end of the stream.
            socket.socket.shutdown(sock, socket.SHUT_RDWR)
            return True
        except OSError:
            return False   # closed already, or handed over to its TLS socket
