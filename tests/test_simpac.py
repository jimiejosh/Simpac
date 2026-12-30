"""Comprehensive automated test suite for Simpac."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from simpac import ReplyMode, Simpac, SimpacConfig
from simpac.server import create_app


def _fast_config(**overrides) -> SimpacConfig:
    """Use zero-download lexical semantic mode for instant deterministic unit tests."""
    params = dict(use_onnx_embeddings=False, graph_similarity_threshold=0.35)
    params.update(overrides)
    return SimpacConfig(**params)


def test_sql_and_semantic_sql_extension():
    with Simpac(":memory:", config=_fast_config()) as db:
        db.sql("CREATE TABLE articles (id INTEGER PRIMARY KEY, title TEXT, body TEXT)")
        db.sql(
            "INSERT INTO articles (title, body) VALUES (?, ?)",
            ("Laptop Guide", "Troubleshooting slow laptop performance and battery drain."),
        )
        db.sql(
            "INSERT INTO articles (title, body) VALUES (?, ?)",
            ("Cooking Guide", "How to bake sourdough bread in a Dutch oven."),
        )

        rows = db.sql(
            "SELECT title, SEMANTIC(body, 'fix slow laptop') AS sem_score "
            "FROM articles ORDER BY sem_score DESC"
        )
        assert len(rows) == 2
        assert rows[0]["title"] == "Laptop Guide"
        assert rows[0]["sem_score"] > rows[1]["sem_score"]


def test_mongo_style_document_crud():
    with Simpac(":memory:", config=_fast_config()) as db:
        rid1 = db.insert(
            "users",
            {"name": "Ada", "role": "Engineer", "score": 98, "meta": {"city": "Lagos"}},
            tags=["team", "core"],
        )
        db.insert(
            "users",
            {"name": "Tunde", "role": "Designer", "score": 84, "meta": {"city": "Abuja"}},
            tags=["team"],
        )

        high_scorers = db.find("users", {"score": {"$gte": 90}, "meta.city": "Lagos"})
        assert len(high_scorers) == 1
        assert high_scorers[0]["data"]["name"] == "Ada"

        assert db.update(rid1, {"score": 99, "role": "Principal Engineer"}) is True
        updated = db.get(rid1)
        assert updated is not None
        assert updated["data"]["score"] == 99

        assert db.delete(rid1) is True
        assert db.get(rid1) is None


def test_semantic_and_fuzzy_recall():
    with Simpac(":memory:", config=_fast_config(fuzzy_recall=True)) as db:
        db.remember(
            "Damaged parcels are eligible for a full refund within 14 days of delivery.",
            tags=["policy", "returns"],
        )
        db.remember(
            "Our weekly engineering standup takes place every Monday at 10 AM.",
            tags=["schedule"],
        )

        # Typo-tolerant opt-in fuzzy recall ("damagd", "parcl", "refnd")
        hits = db.search("damagd parcl refnd policy", top_k=2, fuzzy_recall=True)
        assert len(hits) >= 1
        assert "refund" in hits[0].content.lower()


def test_auto_relationship_graph_under_the_hood():
    with Simpac(":memory:", config=_fast_config()) as db:
        r1 = db.remember(
            "Damaged parcels qualify for a full refund within 14 days.",
            tags=["returns"],
        )
        r2 = db.remember(
            "Email claims@example.com with your order number to start the process.",
            tags=["returns"],
        )
        db.remember("Cats sleep an average of 14 hours per day.", tags=["animals"])

        nbrs = db.neighbors(r1)
        assert any(n["id"] == r2 for n in nbrs)

        # Ask about damaged parcel -> graph should pull in the linked claims email record too
        resp = db.ask("damaged parcel refund")
        hit_ids = {h.id for h in resp.hits}
        assert r1 in hit_ids
        assert r2 in hit_ids


def test_toggleable_memory_decay_and_pruning():
    now = time.time()
    sixty_days_ago = now - (60 * 24 * 3600)

    with Simpac(":memory:", config=_fast_config(memory_decay=True, decay_half_life_hours=24.0)) as db:
        old_unpinned = db.remember(
            "Temporary debug note about database caching.",
            created_at=sixty_days_ago,
            pinned=False,
        )
        old_pinned = db.remember(
            "Core architecture rule about database caching.",
            created_at=sixty_days_ago,
            pinned=True,
        )
        fresh = db.remember(
            "Fresh update about database caching performance.",
            created_at=now,
            pinned=False,
        )

        hits = db.search("database caching", top_k=5, memory_decay=True, record_access=False)
        by_id = {h.id: h for h in hits}
        assert by_id[old_pinned].decay_factor == 1.0
        assert by_id[fresh].decay_factor > 0.9
        # Old unpinned record has decayed near zero
        if old_unpinned in by_id:
            assert by_id[old_unpinned].decay_factor < 0.01

        prune_res = db.run("prune_decayed", threshold=0.05)
        assert old_unpinned in prune_res["pruned_ids"]
        assert db.get(old_pinned) is not None
        assert db.get(fresh) is not None


def test_english_reply_modes_and_custom_llm_hook():
    def fake_llm(prompt: str, context: str) -> str:
        return f"LLM English Reply: Based on Simpac data, refunds are allowed within 14 days."

    with Simpac(":memory:", config=_fast_config(llm_fn=fake_llm)) as db:
        db.remember("Damaged parcels receive a full refund within 14 days.")

        # 1. Offline extractive English mode (default)
        r_ext = db.ask("Can I get a refund for damaged parcels?", mode=ReplyMode.ENGLISH_EXTRACTIVE)
        assert "14 days" in r_ext.answer
        assert r_ext.confidence > 0

        # 2. Data mode
        r_data = db.ask("refund", mode=ReplyMode.DATA)
        assert "Found" in r_data.answer

        # 3. LLM plug-in mode
        r_llm = db.ask("refund?", mode=ReplyMode.ENGLISH_LLM)
        assert r_llm.answer.startswith("LLM English Reply:")


def test_active_commands_and_reactive_triggers():
    triggered = []
    with Simpac(":memory:", config=_fast_config()) as db:
        db.on_insert("events", lambda rec: triggered.append(rec["id"]))
        db.register_command("double_count", lambda: db.run("stats")["records"] * 2)

        rid = db.insert("events", {"title": "Launch Simpac"})
        assert triggered == [rid]
        assert db.run("double_count") == 2

        summary = db.run("summarize")
        assert "Launch Simpac" in summary

        modes = db.run("set_mode", memory_decay=True, fuzzy_recall=False)
        assert modes["memory_decay"] is True
        assert modes["fuzzy_recall"] is False


def test_single_file_persistence(tmp_path: Path):
    db_file = tmp_path / "brain.simpac"
    with Simpac(db_file, config=_fast_config()) as db:
        db.remember("Simpac stores everything in a single portable file.", pinned=True)
        db.sql("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
        db.sql("INSERT INTO kv VALUES ('engine', 'simpac')")

    assert db_file.exists()

    with Simpac(db_file, config=_fast_config()) as db2:
        resp = db2.ask("How does Simpac store data?")
        assert "single portable file" in resp.answer
        rows = db2.sql("SELECT v FROM kv WHERE k = 'engine'")
        assert rows == [{"v": "simpac"}]


def test_fastapi_http_server(tmp_path: Path):
    app = create_app(
        str(tmp_path / "api.simpac"),
        config=_fast_config(),
        api_key="test-secret-key",
    )
    headers = {"Authorization": "Bearer test-secret-key"}
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        r = client.post(
            "/remember",
            json={"text": "Simpac exposes an HTTP API for AI agents.", "tags": ["api"]},
            headers=headers,
        )
        assert r.status_code == 200

        ask_resp = client.post(
            "/ask",
            json={"prompt": "Does Simpac have an API for agents?"},
            headers=headers,
        )
        assert ask_resp.status_code == 200
        assert "HTTP API" in ask_resp.json()["answer"]

        cfg_resp = client.post("/config", json={"memory_decay": True}, headers=headers)
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["memory_decay"] is True

        stats_resp = client.get("/stats", headers=headers)
        assert stats_resp.status_code == 200
        assert stats_resp.json()["records"] == 1
        assert stats_resp.json()["path"] == "api.simpac"
