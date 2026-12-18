"""Contract tests for the full Harbor exporter (task.toml, hashes, reward mapping)."""

import hashlib
import tomllib

from benchmark.proactive_runtime.export_harbor_full import content_hash, dict_to_toml, numeric_rewards


def test_dict_to_toml_roundtrip():
    data = {
        "schema_version": "1.4",
        "task": {"name": "imrewce/demo", "authors": [{"name": "imrewce"}]},
        "metadata": {"annotations": None, "provenance": {"notes": '含中文与"引号"'}},
        "verifier": {"timeout_sec": 900.0, "allowed_hosts": ["dashscope.aliyuncs.com"]},
        "artifacts": [{"source": "/app/workspace"}],
    }
    parsed = tomllib.loads(dict_to_toml(data))
    assert parsed["schema_version"] == "1.4"
    assert parsed["task"]["authors"] == [{"name": "imrewce"}]
    assert "annotations" not in parsed["metadata"]
    assert parsed["metadata"]["provenance"]["notes"] == '含中文与"引号"'
    assert parsed["artifacts"] == [{"source": "/app/workspace"}]


def test_content_hash_matches_harbor_algorithm(tmp_path):
    (tmp_path / "environment").mkdir()
    (tmp_path / "task.toml").write_text('schema_version = "1.4"\n', encoding="utf-8")
    (tmp_path / "instruction.md").write_text("do it\n", encoding="utf-8")
    (tmp_path / "environment/Dockerfile").write_text("FROM ubuntu:24.04\n", encoding="utf-8")
    (tmp_path / "environment/__pycache__").mkdir()
    (tmp_path / "environment/__pycache__/junk.pyc").write_bytes(b"junk")
    files = ["environment/Dockerfile", "instruction.md", "task.toml"]
    outer = hashlib.sha256()
    for relative in files:
        file_hash = hashlib.sha256((tmp_path / relative).read_bytes()).hexdigest()
        outer.update(f"{relative}\0{file_hash}\n".encode())
    assert content_hash(tmp_path) == outer.hexdigest()


def test_numeric_rewards_omits_null_total():
    reward = {
        "reward": None,
        "metrics": {
            "fundamental": {"score": 1.0},
            "timing": {"score": None},
            "memory": {"score": 0.5},
        },
    }
    assert numeric_rewards(reward) == {"fundamental": 1.0, "memory": 0.5}
    reward["reward"] = 0.0
    assert numeric_rewards(reward)["reward"] == 0.0
