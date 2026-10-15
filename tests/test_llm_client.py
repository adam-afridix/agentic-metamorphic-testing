import pytest
import requests

from amt.generation.llm_client import LLMError, OllamaClient, strip_thinking


class FakeResponse:
    def __init__(self, status=200, body=None, text=""):
        self.status_code = status
        self._body = body
        self.text = text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, post_results, tags=None):
        self.post_results = list(post_results)
        self.posts = []
        self.tags = tags or {"models": [{"name": "qwen3:4b"}]}

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        r = self.post_results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def get(self, url, timeout=None):
        return FakeResponse(200, self.tags)


def ok(text):
    return FakeResponse(200, {"message": {"role": "assistant", "content": text}})


def client(session, **kw):
    return OllamaClient(session=session, sleep=lambda s: None, **kw)


def test_strip_thinking_handles_closed_and_unterminated_blocks():
    assert strip_thinking("<think>plan</think>\n{\"a\": 1}") == '{"a": 1}'
    assert strip_thinking('{"a": 1}<think>unfinished') == '{"a": 1}'


def test_chat_payload_disables_thinking_and_sets_json_mode_and_seed():
    s = FakeSession([ok("<think>x</think>hello")])
    out = client(s).chat([{"role": "user", "content": "hi"}], json_mode=True)
    assert out == "hello"
    url, payload = s.posts[0]
    assert url.endswith("/api/chat")
    assert payload["think"] is False and payload["format"] == "json" and payload["stream"] is False
    assert payload["options"]["seed"] == 42 and payload["model"] == "qwen3:4b"


def test_retries_connection_errors_then_succeeds():
    s = FakeSession([requests.ConnectionError("down"), FakeResponse(503), ok("fine")])
    assert client(s).chat([]) == "fine"
    assert len(s.posts) == 3


def test_gives_up_after_max_retries():
    s = FakeSession([requests.Timeout("slow")] * 3)
    with pytest.raises(LLMError):
        client(s, max_retries=2).chat([])
    assert len(s.posts) == 3


def test_client_errors_are_not_retried():
    s = FakeSession([FakeResponse(404, text="model not found")])
    with pytest.raises(LLMError, match="404"):
        client(s).chat([])
    assert len(s.posts) == 1


def test_malformed_body_raises():
    s = FakeSession([FakeResponse(200, {"oops": 1})])
    with pytest.raises(LLMError):
        client(s).chat([])


def test_is_available_checks_model_name():
    assert client(FakeSession([])).is_available()
    assert not client(FakeSession([], tags={"models": [{"name": "llama2:7b-chat"}]})).is_available()


@pytest.mark.slow
def test_live_qwen_roundtrip():
    c = OllamaClient.from_config(num_predict=40)
    if not c.is_available():
        pytest.skip("Ollama or qwen3:4b not available")
    assert '"ok"' in c.chat([{"role": "user", "content": 'Reply with JSON {"ok": true}'}], json_mode=True)


def test_server_error_retry_changes_the_seed_and_adds_a_repeat_penalty_without_touching_the_first_request():
    s = FakeSession([FakeResponse(500, text='{"error":"prediction aborted, token repeat limit reached"}'), ok("fine")])
    assert client(s).chat([{"role": "user", "content": "hi"}]) == "fine"
    first, second = s.posts[0][1], s.posts[1][1]
    assert first["options"]["seed"] == 42 and "repeat_penalty" not in first["options"]
    assert second["options"]["seed"] == 43 and second["options"]["repeat_penalty"] == 1.1
    assert second["messages"] == first["messages"]


def test_connection_errors_are_retried_unchanged():
    s = FakeSession([requests.ConnectionError("down"), ok("fine")])
    client(s).chat([])
    assert s.posts[0][1]["options"] == s.posts[1][1]["options"]


def test_final_error_carries_ollamas_own_message():
    s = FakeSession([FakeResponse(500, text='{"error":"prediction aborted, token repeat limit reached"}')] * 3)
    with pytest.raises(LLMError, match="token repeat limit reached"):
        client(s, max_retries=2).chat([])
    assert [p[1]["options"]["seed"] for p in s.posts] == [42, 43, 44]
