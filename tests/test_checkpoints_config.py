import pytest

from forgeron.checkpoints import CheckpointManager
from forgeron.config import Config, write_default_config


def test_undo_restores_turn_by_turn(tmp_path):
    cp = CheckpointManager()
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("v1")
    cp.begin_turn("t1")
    cp.record(a)
    a.write_text("v2")
    cp.begin_turn("t2")
    cp.record(a)
    a.write_text("v3")
    cp.record(b)
    b.write_text("nouveau")
    cp.begin_turn("t3")  # tour sans modification : ignoré par undo
    diff = cp.session_diff(tmp_path)
    assert "-v1" in diff and "+v3" in diff and "b.txt" in diff
    actions = cp.undo()
    assert len(actions) == 2 and a.read_text() == "v2" and not b.exists()
    cp.undo()
    assert a.read_text() == "v1"
    assert cp.undo() == []


def test_config_layers(tmp_path, monkeypatch, isolated_home):
    user_cfg = write_default_config()
    assert user_cfg.exists()
    ws = tmp_path / "proj"
    (ws / ".forgeron").mkdir(parents=True)
    (ws / ".forgeron" / "config.toml").write_text('model = "projet-model"\n[ollama]\nnum_ctx = 4096\n')
    cfg = Config.load(ws)
    assert cfg.get("model") == "projet-model" and cfg.context_window == 4096
    assert cfg.get("web.enabled") is True
    monkeypatch.setenv("FORGERON_MODEL", "env-model")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9999")
    cfg = Config.load(ws, {"approval_mode": "suggest"})
    assert cfg.get("model") == "env-model"
    assert cfg.get("ollama.host") == "http://127.0.0.1:9999"
    assert cfg.get("approval_mode") == "suggest"


def test_config_validation():
    with pytest.raises(ValueError):
        Config.load(None, {"approval_mode": "yolo"})
    with pytest.raises(ValueError):
        Config.load(None, {"provider": "openai-paid"})


def test_profiles_routing():
    from forgeron.profiles import route

    assert [p.name for p in route("Implémente l'algorithme de Dijkstra sur un graphe")][0] == "algo"
    assert "ml" in [p.name for p in route("Entraîne un réseau de neurones avec scikit-learn")]
    assert "bugfix" in [p.name for p in route("Le test échoue avec une exception")]
    assert route("bonjour") == []


def test_model_recommendation_by_memory():
    from forgeron.llm import recommend_model

    assert recommend_model(32, 4)[0] == "qwen3-coder:30b"
    assert recommend_model(16, None)[0] == "qwen3:8b"
    assert recommend_model(8, None)[0] == "qwen3:4b"
    assert recommend_model(16, 24)[0] == "qwen3-coder:30b"
