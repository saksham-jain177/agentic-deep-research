import openrouter_models as models


def model_entry(model_id, *, prompt="0", completion="0", inputs=None, outputs=None, modality=None):
    architecture = {}
    if inputs is not None:
        architecture["input_modalities"] = inputs
    if outputs is not None:
        architecture["output_modalities"] = outputs
    if modality is not None:
        architecture["modality"] = modality
    return {
        "id": model_id,
        "pricing": {"prompt": prompt, "completion": completion},
        "architecture": architecture,
        "context_length": 65536,
    }


def test_catalog_keeps_only_explicitly_free_text_chat_models():
    payload = {
        "data": [
            model_entry("baidu/ernie-5.5-flash-preview:free", inputs=["text"], outputs=["text"]),
            # A :free suffix is not enough if catalog pricing says otherwise.
            model_entry("vendor/paid:free", prompt="0.1", inputs=["text"], outputs=["text"]),
            # Missing prices are unknown, not free.
            {"id": "vendor/unknown:free", "architecture": {"modality": "text->text"}},
            # Zero-priced audio output is not a chat model.
            model_entry("vendor/audio:free", inputs=["text"], outputs=["audio"]),
            # The old selected model should be absent if the provider removed it.
        ]
    }

    parsed = models.parse_free_chat_models(payload)

    assert [item["id"] for item in parsed] == ["baidu/ernie-5.5-flash-preview:free"]
    assert parsed[0]["context"] == 65536


def test_catalog_parser_supports_compact_text_modality_and_rejects_bad_payloads():
    parsed = models.parse_free_chat_models({
        "models": [model_entry("vendor/chat:free", modality="text+image->text")]
    })
    assert [item["id"] for item in parsed] == ["vendor/chat:free"]
    assert models.parse_free_chat_models([]) == []
    assert models.parse_free_chat_models({"data": "not-a-list"}) == []


def test_catalog_fetch_returns_empty_on_http_failure_and_never_fabricates_fallback(monkeypatch):
    class Response:
        def raise_for_status(self):
            raise RuntimeError("HTTP 503")

    monkeypatch.setattr(models.requests, "get", lambda *a, **k: Response())
    assert models.fetch_free_chat_models("test-key") == []
    assert models.fetch_free_chat_models(None) == []


def test_probe_refuses_unverified_paid_or_non_chat_models_without_network(monkeypatch):
    calls = []
    monkeypatch.setattr(models.requests, "post", lambda *a, **k: calls.append((a, k)))
    assert not models.probe_free_chat_model(
        {"id": "vendor/paid", "free": False, "architecture": {"modality": "text->text"}},
        "test-key",
    )
    assert not models.probe_free_chat_model(
        {"id": "vendor/audio", "free": True, "architecture": {"modality": "text->audio"}},
        "test-key",
    )
    assert calls == []


def test_probe_requires_nonempty_completion_and_uses_bounded_tokens(monkeypatch):
    sent = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, **kwargs):
        sent["url"] = url
        sent.update(kwargs)
        return Response()

    monkeypatch.setattr(models.requests, "post", fake_post)
    free_model = {
        "id": "baidu/ernie-5.5-flash-preview:free",
        "free": True,
        "pricing": {"prompt": "0", "completion": "0"},
        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
    }

    assert models.probe_free_chat_model(free_model, "test-key") is True
    assert sent["json"]["model"] == free_model["id"]
    assert sent["json"]["max_tokens"] == models.MODEL_PROBE_MAX_TOKENS
    assert sent["json"]["stream"] is not True


def test_verify_models_caps_attempts_and_only_returns_successful_free_chat_models():
    candidates = [
        {"id": "paid", "free": False, "architecture": {"modality": "text->text"}},
        {"id": "audio", "free": True, "architecture": {"modality": "text->audio"}},
        *[
            {
                "id": f"candidate-{i}",
                "free": True,
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"modality": "text->text"},
            }
            for i in range(5)
        ],
    ]
    attempted = []

    def probe(model, api_key):
        attempted.append(model["id"])
        return model["id"] == "candidate-1"

    verified = models.verify_free_chat_models(
        candidates, "test-key", max_attempts=3, max_verified=2, probe=probe
    )

    assert attempted == ["candidate-0", "candidate-1", "candidate-2"]
    assert [item["id"] for item in verified] == ["candidate-1"]


def test_default_model_prefers_verified_request_or_first_verified():
    verified = [{"id": "model-a"}, {"id": "model-b"}]
    assert models.choose_default_model(verified, "model-b") == "model-b"
    assert models.choose_default_model(verified, "removed-model") == "model-a"
    assert models.choose_default_model([], "removed-model") is None


def test_default_model_prefers_openrouter_free_router():
    router = models.PREFERRED_FREE_CHAT_MODEL
    verified = [{"id": "heavy-reasoner"}, {"id": router}]
    assert models.choose_default_model(verified) == router
    # An explicit saved choice still wins.
    assert models.choose_default_model(verified, "heavy-reasoner") == "heavy-reasoner"
    assert models.LAST_KNOWN_GOOD_FREE_MODEL == router


def test_all_llm_stages_follow_the_validated_primary_model(monkeypatch):
    import draft_agent
    import evidence_extractor
    import verification_node
    import contradiction_detector

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "verified-model")
    for env_name in ("EVIDENCE_EXTRACTOR_MODEL", "VERIFICATION_MODEL", "CONTRADICTION_MODEL"):
        monkeypatch.delenv(env_name, raising=False)

    constructed = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            constructed.append(kwargs["model"])

    for module in (draft_agent, evidence_extractor, verification_node, contradiction_detector):
        monkeypatch.setattr(module, "ChatOpenAI", FakeChatOpenAI)
        monkeypatch.setattr(module, "llm", None)
        monkeypatch.setattr(module, "_llm_cfg", {"api_key": None, "base_url": None, "model": None})
        assert module._get_llm() is not None

    assert constructed == ["verified-model"] * 4
