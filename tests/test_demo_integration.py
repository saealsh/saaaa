"""اختبارات خدمة ملفات الديمو الثابتة من FastAPI."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient مع demo dir صحيح."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("CIE_DATA_ROOT", str(data_dir))

    # نستخدم demo الفعلي الموجود
    demo_dir = Path(__file__).parent.parent / "demo"
    if demo_dir.exists():
        monkeypatch.setenv("CIE_DEMO_DIR", str(demo_dir))

    import importlib
    from fastapi.testclient import TestClient
    import src.api.main
    importlib.reload(src.api.main)

    with TestClient(src.api.main.app) as c:
        yield c


@pytest.mark.skipif(
    not (Path(__file__).parent.parent / "demo").exists(),
    reason="مجلد الديمو غير موجود",
)
class TestDemoIntegration:
    """اختبار أن ملفات الديمو تُخدَم وتربط الـ API."""

    def test_index_served(self, client):
        r = client.get("/index.html")
        assert r.status_code == 200
        assert "html" in r.headers.get("content-type", "").lower()

    def test_index_includes_api_client(self, client):
        r = client.get("/index.html")
        assert "api-client.js" in r.text

    def test_index_includes_shared(self, client):
        r = client.get("/index.html")
        assert "shared.js" in r.text

    def test_all_pages_served(self, client):
        pages = ["index.html", "calls.html", "uploads.html",
                 "graph.html", "speakers.html", "reports.html",
                 "reviews.html"]
        for page in pages:
            r = client.get(f"/{page}")
            assert r.status_code == 200, f"الصفحة {page} لا تُخدَم"

    def test_assets_served(self, client):
        r = client.get("/assets/shared.js")
        assert r.status_code == 200
        assert r.headers.get("content-type", "").startswith(
            ("application/javascript", "text/javascript")
        )

        r = client.get("/assets/api-client.js")
        assert r.status_code == 200
        # المحتوى يحوي طبقة الـ live API
        assert "liveApi" in r.text
        assert "_fallbackApi" in r.text

    def test_styles_served(self, client):
        r = client.get("/assets/styles.css")
        assert r.status_code == 200
        assert "text/css" in r.headers.get("content-type", "").lower()

    def test_reviews_page_loads(self, client):
        r = client.get("/reviews.html")
        assert r.status_code == 200
        assert "التدقيق البشري" in r.text
        assert "api-client.js" in r.text

    def test_api_endpoints_still_work(self, client):
        # API لا يزال يعمل رغم خدمة الـ HTML
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
