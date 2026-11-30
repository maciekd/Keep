"""A request another thread hangs up on: its reader ends, the server sees the hang-up, and
nothing is sent again — over real sockets on localhost, since that is where it can fail."""
import re
import socket
import threading
from unittest.mock import PropertyMock, patch

import httpx
import pytest

from assistant.llm.CancellableConnection import CancellableConnection
from assistant.llm.ClaudeLLM import ClaudeLLM
from common.RequestKilledException import RequestKilledException
from tests.unit.waiting import FAILURE_BOUND, wait_until

STREAM_HEAD = (b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"
               b"24\r\nevent: ping\ndata: {\"type\": \"ping\"}\n\n\r\n")


class StalledServer:
    """Takes HTTP requests on localhost and never finishes an answer: it sends `head` — nothing,
    or the start of a streamed response — and then waits for the client to hang up."""

    def __init__(self, head: bytes = b""):
        self.head = head
        self.requests = 0
        self.hung_up = threading.Event()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._stall, args=(conn,), daemon=True).start()

    def _stall(self, conn: socket.socket):
        with conn:
            if not self._read_request(conn):
                return
            conn.sendall(self.head)
            self.requests += 1
            try:
                while conn.recv(4096):
                    pass
            except OSError:
                pass
            self.hung_up.set()

    @staticmethod
    def _read_request(conn: socket.socket) -> bool:
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(65536)
            if not chunk:
                return False
            data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        length = re.search(rb"content-length: (\d+)", head, re.IGNORECASE)
        while length and len(body) < int(length.group(1)):
            body += conn.recv(65536)
        return True

    def close(self):
        self._listener.close()


@pytest.fixture
def stalled():
    servers = []

    def start(head: bytes = b"") -> StalledServer:
        servers.append(StalledServer(head))
        return servers[-1]
    yield start
    for server in servers:
        server.close()


class Reader:
    """Runs *read* on a thread of its own and keeps what ended it."""

    def __init__(self, read):
        self.error = None
        self._thread = threading.Thread(target=self._run, args=(read,), daemon=True)
        self._thread.start()

    def _run(self, read):
        try:
            read()
        except Exception as e:
            self.error = e

    def ended(self) -> bool:
        self._thread.join(FAILURE_BOUND)
        return not self._thread.is_alive()


def _read_stream(client: httpx.Client, url: str):
    with client.stream("GET", url) as response:
        for _ in response.iter_raw():
            pass


class TestCut:
    def test_a_reader_waiting_for_the_response_is_ended_and_the_server_sees_the_hang_up(self, stalled):
        server, connection = stalled(), CancellableConnection()
        client = httpx.Client(event_hooks=connection.event_hooks())
        reader = Reader(lambda: client.get(server.url))
        assert wait_until(lambda: server.requests == 1)

        assert connection.cut() == 1

        assert reader.ended()
        assert isinstance(reader.error, httpx.TransportError)
        assert server.hung_up.wait(FAILURE_BOUND)

    def test_a_reader_in_the_middle_of_a_stream_is_ended_and_the_server_sees_the_hang_up(self, stalled):
        server, connection = stalled(STREAM_HEAD), CancellableConnection()
        client = httpx.Client(event_hooks=connection.event_hooks())
        reader = Reader(lambda: _read_stream(client, server.url))
        assert wait_until(lambda: server.requests == 1)

        connection.cut()

        assert reader.ended()
        assert isinstance(reader.error, httpx.TransportError)
        assert server.hung_up.wait(FAILURE_BOUND)

    def test_nothing_is_sent_after_the_cut_until_the_reset(self, stalled):
        """The SDK answers the transport error of the request that was cut by sending it again."""
        server, connection = stalled(), CancellableConnection()
        client = httpx.Client(event_hooks=connection.event_hooks())
        connection.cut()

        with pytest.raises(httpx.TransportError):
            client.get(server.url)
        assert server.requests == 0

        connection.reset()
        reader = Reader(lambda: client.get(server.url))
        assert wait_until(lambda: server.requests == 1)
        connection.cut()
        assert reader.ended()

    def test_a_connection_that_opens_after_the_cut_is_hung_up_at_once(self):
        """The kill can land between the request's hook and its connect."""
        ours, theirs = socket.socketpair()
        theirs.settimeout(FAILURE_BOUND)
        stream = type("Stream", (), {"get_extra_info": lambda self, name: ours})()
        connection = CancellableConnection()
        connection.cut()

        connection._on_network_event("connection.connect_tcp.complete", {"return_value": stream})

        assert theirs.recv(1) == b""


@patch("assistant.llm.ClaudeLLM.claude_default_headers", return_value=None)
@patch.object(ClaudeLLM, "api_key", new_callable=PropertyMock, return_value="k")
class TestClaudeHangsUpOnAKill:
    """ClaudeLLM over the real SDK: a request killed while Anthropic is answering it."""

    def _streaming(self, llm: ClaudeLLM) -> Reader:
        return Reader(lambda: list(llm.create_streaming_completion([{"role": "user", "content": "hi"}])))

    def test_the_killed_request_ends_as_killed_and_anthropic_sees_the_hang_up(self, _key, _headers, stalled, monkeypatch):
        server = stalled(STREAM_HEAD)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        llm = ClaudeLLM("claude-opus-5-5")
        llm.initialize()
        reader = self._streaming(llm)
        assert wait_until(lambda: server.requests == 1)

        llm.cancel()

        assert reader.ended()
        assert isinstance(reader.error, RequestKilledException)
        assert server.hung_up.wait(FAILURE_BOUND)

    def test_the_request_after_a_killed_one_goes_out(self, _key, _headers, stalled, monkeypatch):
        server = stalled(STREAM_HEAD)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        llm = ClaudeLLM("claude-opus-5-5")
        llm.initialize()
        first = self._streaming(llm)
        assert wait_until(lambda: server.requests == 1)
        llm.cancel()
        assert first.ended()

        second = self._streaming(llm)

        assert wait_until(lambda: server.requests == 2)
        llm.cancel()
        assert second.ended()
