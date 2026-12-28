"""线上入口、复验页和离线导出使用同一份历史研究。"""
import json
import re

from app import app


def test_workbench_preserves_both_research_pages():
    client = app.test_client()
    home = client.get("/").get_data(as_text=True)
    assert "A 股量化研究台" in home
    assert 'href="/rotation"' in home and 'href="/research"' in home
    archive = client.get("/research")
    assert archive.status_code == 200
    assert 'href="/rotation"' in archive.get_data(as_text=True)


def test_history_page():
    page = app.test_client().get("/rotation")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert 'href="/research"' in html and "A 股量化研究台" in html
    assert "/static/rotation.css" in html and "/static/rotation.js" in html
    body = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    from research.rotation.publish import checked_page

    assert body and json.loads(body[1]) == checked_page()


def test_independent_export_without_credentials(tmp_path):
    from research.rotation.publish import checked_page, render_offline

    target = tmp_path / "导出" / "量化研究.html"
    obj = checked_page()
    render_offline(obj, target)
    html = target.read_text(encoding="utf8")
    assert "A 股量化研究台" in html
    assert "/static/" not in html and 'href="/research"' not in html
    assert 'src="http' not in html and 'href="http' not in html
    body = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    assert body and json.loads(body[1]) == obj
