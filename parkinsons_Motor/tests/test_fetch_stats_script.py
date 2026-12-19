"""Offline unit tests for scripts/fetch_stats.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fetch_stats.py"
SPEC = importlib.util.spec_from_file_location("fetch_stats", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
fetch_stats = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch_stats)

SAMPLE_STATS = {
    "fetched_at_utc": "2026-12-12 09:00 UTC",
    "pypi": {
        "package": "openenv-parkinsons-motor",
        "version": "0.2.1",
        "last_day": 12,
        "last_week": 84,
        "last_month": 320,
        "total_no_mirrors": 320,
        "status": "ok",
    },
    "hf_space": {
        "id": "virustechhacks/parkinsons_Motor",
        "likes": 5,
        "stage": "RUNNING",
        "status": "ok",
    },
    "hf_model": {
        "id": "virustechhacks/dbs-grpo-qwen3-4b",
        "downloads": 42,
        "likes": 3,
        "status": "ok",
    },
    "github": {
        "repo": "VirusHacks/parkinson-disease",
        "stars": 10,
        "forks": 13,
        "open_issues": 81,
        "views_14d": 250,
        "unique_visitors_14d": 90,
        "clones_14d": 40,
        "unique_cloners_14d": 15,
        "status": "ok",
    },
}


@pytest.mark.parametrize(
    "views_error",
    [
        subprocess.TimeoutExpired("gh", 12, stderr=b"private auth output"),
        FileNotFoundError("gh"),
    ],
    ids=["timeout", "missing-gh"],
)
def test_failed_views_lookup_preserves_public_stats_and_clones(
    monkeypatch, capsys, views_error
) -> None:
    repo = {"stargazers_count": 10, "forks_count": 13, "open_issues_count": 81}
    monkeypatch.setattr(fetch_stats, "_http_json", lambda url, headers: (200, repo))
    monkeypatch.setattr(fetch_stats.shutil, "which", lambda name: "gh")
    clones = subprocess.CompletedProcess(["gh"], 0, stdout='{"count": 40, "uniques": 15}')
    run = Mock(side_effect=[views_error, clones])
    monkeypatch.setattr(subprocess, "run", run)

    result = fetch_stats.fetch_github()

    assert result == {**SAMPLE_STATS["github"], "views_14d": None, "unique_visitors_14d": None}
    assert capsys.readouterr() == ("", "")
    assert [call.args[0][-1] for call in run.call_args_list] == [
        f"repos/{fetch_stats.GH_REPO}/traffic/views",
        f"repos/{fetch_stats.GH_REPO}/traffic/clones",
    ]
    for call in run.call_args_list:
        assert 0 < call.kwargs["timeout"] < float("inf")
        assert call.kwargs["capture_output"]


def test_render_markdown_includes_all_sections() -> None:
    md = fetch_stats.render_markdown(SAMPLE_STATS)
    assert "openenv-parkinsons-motor" in md
    assert "`0.2.1`" in md
    assert "RUNNING" in md
    assert "250 views (90 unique)" in md


def test_render_text_handles_missing_values() -> None:
    sparse = {
        **SAMPLE_STATS,
        "pypi": {**SAMPLE_STATS["pypi"], "last_day": None, "version": None},
        "github": {**SAMPLE_STATS["github"], "views_14d": None, "clones_14d": None},
    }
    text = fetch_stats.render_text(sparse)
    assert "day: —" in text
    assert "14d views" not in text


# --- Malformed provider responses (#427) ---------------------------------------------

PYPI_OK = {
    "pypi.org/pypi/": (200, {"info": {"version": "0.2.1"}}),
    "/recent": (200, {"data": {"last_day": 12, "last_week": 84, "last_month": 320}}),
    "/overall": (
        200,
        {
            "data": [
                {"category": "without_mirrors", "downloads": 300},
                {"category": "without_mirrors", "downloads": 20},
                {"category": "with_mirrors", "downloads": 999},
            ]
        },
    ),
}


def _serve(monkeypatch, answers: dict[str, tuple[int, object]]) -> None:
    """Answer _http_json from a table of URL fragments, so no test touches the network."""

    def fake(url: str, headers: dict[str, str] | None = None) -> tuple[int, object]:
        for fragment, answer in answers.items():
            if fragment in url:
                return answer
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(fetch_stats, "_http_json", fake)


def test_well_formed_pypi_responses_are_ok(monkeypatch) -> None:
    _serve(monkeypatch, PYPI_OK)
    assert fetch_stats.fetch_pypi() == SAMPLE_STATS["pypi"]


@pytest.mark.parametrize(
    "meta",
    [None, [], {"info": None}, {"info": []}, {"info": {}}, {"info": {"version": 2}}],
    ids=["not-json", "list", "info-null", "info-list", "no-version", "version-int"],
)
def test_malformed_pypi_metadata_only_loses_the_version(monkeypatch, meta) -> None:
    _serve(monkeypatch, {**PYPI_OK, "pypi.org/pypi/": (200, meta)})
    result = fetch_stats.fetch_pypi()
    assert result == {
        **SAMPLE_STATS["pypi"],
        "version": None,
        "status": "partial (malformed: version)",
    }


@pytest.mark.parametrize(
    "recent",
    [None, [], {}, {"data": None}, {"data": []}, {"data": {"last_day": "12", "last_month": -1}}],
    ids=["not-json", "list", "no-data", "data-null", "data-list", "wrong-types"],
)
def test_malformed_recent_downloads_keep_the_other_fields(monkeypatch, recent) -> None:
    _serve(monkeypatch, {**PYPI_OK, "/recent": (200, recent)})
    result = fetch_stats.fetch_pypi()
    assert result["last_day"] is None
    assert result["last_week"] is None
    assert result["last_month"] is None
    assert result["version"] == "0.2.1"
    assert result["total_no_mirrors"] == 320
    assert result["status"] == "partial (malformed: last_day, last_week, last_month)"


def test_zero_counts_are_kept_and_only_the_bad_field_is_dropped(monkeypatch) -> None:
    recent = {"data": {"last_day": 0, "last_week": True, "last_month": 5}}
    overall = {"data": [{"category": "with_mirrors", "downloads": 7}]}
    _serve(monkeypatch, {**PYPI_OK, "/recent": (200, recent), "/overall": (200, overall)})
    result = fetch_stats.fetch_pypi()
    assert result["last_day"] == 0
    assert result["last_week"] is None
    assert result["last_month"] == 5
    assert result["total_no_mirrors"] == 0
    assert result["status"] == "partial (malformed: last_week)"


@pytest.mark.parametrize(
    "overall",
    [
        None,
        {"data": {}},
        {"data": [{"category": "without_mirrors", "downloads": None}]},
        {"data": [{"category": "without_mirrors"}]},
        {"data": [{"category": "without_mirrors", "downloads": "12"}]},
        {
            "data": [
                {"category": "without_mirrors", "downloads": 300},
                {"category": "without_mirrors", "downloads": 2.5},
            ]
        },
    ],
    ids=["not-json", "data-dict", "count-null", "count-missing", "count-string", "one-bad-row"],
)
def test_a_malformed_overall_total_is_unknown_not_too_low(monkeypatch, overall) -> None:
    _serve(monkeypatch, {**PYPI_OK, "/overall": (200, overall)})
    result = fetch_stats.fetch_pypi()
    assert result["total_no_mirrors"] is None
    assert result["last_month"] == 320
    assert result["status"] == "partial (malformed: total_no_mirrors)"


def test_pypi_with_nothing_usable_is_unavailable(monkeypatch) -> None:
    _serve(
        monkeypatch, {"pypi.org/pypi/": (200, []), "/recent": (200, None), "/overall": (200, "x")}
    )
    result = fetch_stats.fetch_pypi()
    assert result["status"] == "unavailable (malformed response)"
    assert all(
        result[key] is None
        for key in ("version", "last_day", "last_week", "last_month", "total_no_mirrors")
    )


@pytest.mark.parametrize(
    ("recent_status", "expected"),
    [(404, "indexing (updates ~24h after first publish)"), (503, "unavailable (HTTP 503)")],
)
def test_http_errors_keep_their_status(monkeypatch, recent_status, expected) -> None:
    _serve(monkeypatch, {**PYPI_OK, "/recent": (recent_status, None)})
    assert fetch_stats.fetch_pypi()["status"] == expected


# --- Partial HTTP failures on the PyPI metadata and overall endpoints (#557) ---


@pytest.mark.parametrize(
    ("answers", "version", "total", "expected"),
    [
        ({}, "0.2.1", 320, "ok"),
        (
            {"pypi.org/pypi/": (503, None)},
            None,
            320,
            "partial (HTTP 503: version)",
        ),
        (
            {"/overall": (503, None)},
            "0.2.1",
            None,
            "partial (HTTP 503: total_no_mirrors)",
        ),
        (
            {"pypi.org/pypi/": (503, None), "/overall": (503, None)},
            None,
            None,
            "partial (HTTP 503: version, total_no_mirrors)",
        ),
        (
            {"pypi.org/pypi/": (404, None), "/overall": (500, None)},
            None,
            None,
            "partial (HTTP 404: version; HTTP 500: total_no_mirrors)",
        ),
    ],
    ids=[
        "all-success",
        "metadata-failure",
        "overall-failure",
        "both-failures",
        "different-statuses",
    ],
)
def test_pypi_endpoint_http_failures_are_reported(
    monkeypatch, answers, version, total, expected
) -> None:
    _serve(monkeypatch, {**PYPI_OK, **answers})
    result = fetch_stats.fetch_pypi()
    assert (result["version"], result["total_no_mirrors"]) == (version, total)
    assert (result["last_day"], result["last_week"], result["last_month"]) == (12, 84, 320)
    assert result["status"] == expected


def test_partial_pypi_failure_keeps_zero_counts(monkeypatch) -> None:
    recent = {"data": {"last_day": 0, "last_week": 84, "last_month": 0}}
    _serve(
        monkeypatch,
        {
            **PYPI_OK,
            "/recent": (200, recent),
            "pypi.org/pypi/": (503, None),
            "/overall": (503, None),
        },
    )
    result = fetch_stats.fetch_pypi()
    assert (result["last_day"], result["last_week"], result["last_month"]) == (0, 84, 0)
    assert result["status"] == "partial (HTTP 503: version, total_no_mirrors)"


def test_failed_metadata_and_malformed_counts_are_both_reported(monkeypatch) -> None:
    recent = {"data": {"last_day": 12, "last_week": "84", "last_month": 320}}
    _serve(
        monkeypatch,
        {**PYPI_OK, "/recent": (200, recent), "pypi.org/pypi/": (503, None)},
    )
    result = fetch_stats.fetch_pypi()
    assert result["last_week"] is None
    assert result["status"] == "partial (malformed: last_week; HTTP 503: version)"


def test_recent_404_indexing_status_is_kept_when_metadata_fails(monkeypatch) -> None:
    _serve(
        monkeypatch,
        {
            **PYPI_OK,
            "/recent": (404, None),
            "pypi.org/pypi/": (503, None),
            "/overall": (503, None),
        },
    )
    assert fetch_stats.fetch_pypi()["status"] == "indexing (updates ~24h after first publish)"


def test_partial_pypi_status_renders_in_all_formats(monkeypatch, capsys) -> None:
    _serve(
        monkeypatch,
        {
            **PYPI_OK,
            "pypi.org/pypi/": (503, None),
            "/api/spaces/": (200, {"likes": 5, "runtime": {"stage": "RUNNING"}}),
            "/api/models/": (200, {"downloads": 42, "likes": 3}),
            "api.github.com": (
                200,
                {"stargazers_count": 10, "forks_count": 13, "open_issues_count": 81},
            ),
        },
    )
    monkeypatch.setattr(fetch_stats.shutil, "which", lambda name: None)

    assert fetch_stats.main(["--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["pypi"]["status"] == "partial (HTTP 503: version)"

    assert fetch_stats.main(["--markdown"]) == 0
    assert "partial (HTTP 503: version)" in capsys.readouterr().out

    assert fetch_stats.main([]) == 0
    assert "partial (HTTP 503: version)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("body", "likes", "stage", "status"),
    [
        ({"likes": 0, "runtime": {"stage": "RUNNING"}}, 0, "RUNNING", "ok"),
        ({"likes": 5, "runtime": {}}, 5, None, "partial (malformed: stage)"),
        (
            {"likes": "5", "runtime": {"stage": "RUNNING"}},
            None,
            "RUNNING",
            "partial (malformed: likes)",
        ),
        ({"likes": "5", "runtime": "RUNNING"}, None, None, "unavailable (malformed response)"),
        ([], None, None, "unavailable (malformed response)"),
        (None, None, None, "unavailable (malformed response)"),
    ],
    ids=["zero-likes", "no-stage", "likes-string", "nothing-usable", "list", "not-json"],
)
def test_hugging_face_space_shapes(monkeypatch, body, likes, stage, status) -> None:
    _serve(monkeypatch, {"/api/spaces/": (200, body)})
    result = fetch_stats.fetch_hf_space()
    assert (result["likes"], result["stage"], result["status"]) == (likes, stage, status)


@pytest.mark.parametrize(
    ("body", "downloads", "likes", "status"),
    [
        ({"downloads": 0, "likes": 0}, 0, 0, "ok"),
        ({"downloads": [], "likes": 3}, None, 3, "partial (malformed: downloads)"),
        ({"downloads": 42}, 42, None, "partial (malformed: likes)"),
        ("downloads", None, None, "unavailable (malformed response)"),
    ],
    ids=["zeros", "downloads-list", "no-likes", "string"],
)
def test_hugging_face_model_shapes(monkeypatch, body, downloads, likes, status) -> None:
    _serve(monkeypatch, {"/api/models/": (200, body)})
    result = fetch_stats.fetch_hf_model()
    assert (result["downloads"], result["likes"], result["status"]) == (downloads, likes, status)


def test_unexpected_github_repo_fields_are_dropped(monkeypatch) -> None:
    _serve(
        monkeypatch,
        {
            "api.github.com": (
                200,
                {"stargazers_count": "10", "forks_count": 13, "open_issues_count": 0},
            )
        },
    )
    monkeypatch.setattr(fetch_stats.shutil, "which", lambda name: None)
    result = fetch_stats.fetch_github()
    assert (result["stars"], result["forks"], result["open_issues"]) == (None, 13, 0)
    assert result["status"] == "partial (malformed: stars)"


@pytest.mark.parametrize(
    ("views", "expected_views"),
    [
        (subprocess.CompletedProcess(["gh"], 0, stdout="[]"), (None, None)),
        (subprocess.CompletedProcess(["gh"], 0, stdout="not json"), (None, None)),
        (
            subprocess.CompletedProcess(["gh"], 0, stdout='{"count": "250", "uniques": 90}'),
            (None, 90),
        ),
        (subprocess.CompletedProcess(["gh"], 1, stdout=""), (None, None)),
        (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"), (None, None)),
    ],
    ids=["list", "not-json", "count-string", "gh-error", "not-utf8"],
)
def test_malformed_gh_traffic_only_loses_that_measurement(
    monkeypatch, views, expected_views
) -> None:
    repo = {"stargazers_count": 10, "forks_count": 13, "open_issues_count": 81}
    _serve(monkeypatch, {"api.github.com": (200, repo)})
    monkeypatch.setattr(fetch_stats.shutil, "which", lambda name: "gh")
    clones = subprocess.CompletedProcess(["gh"], 0, stdout='{"count": 0, "uniques": 0}')
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=[views, clones]))

    result = fetch_stats.fetch_github()

    assert (result["views_14d"], result["unique_visitors_14d"]) == expected_views
    assert (result["clones_14d"], result["unique_cloners_14d"]) == (0, 0)
    assert (result["stars"], result["status"]) == (10, "ok")


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.status = 200
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"likes": 5}', (200, {"likes": 5})),
        (b"\xff\xfe not utf-8", (200, None)),
        (b"<html>oops", (200, None)),
    ],
    ids=["json", "not-utf8", "not-json"],
)
def test_http_json_keeps_the_status_of_a_body_it_cannot_read(monkeypatch, body, expected) -> None:
    monkeypatch.setattr(
        fetch_stats.urllib.request, "urlopen", lambda req, timeout: _FakeResponse(body)
    )
    assert fetch_stats._http_json("https://example.invalid/api") == expected


def test_a_malformed_provider_does_not_stop_the_report(monkeypatch, capsys) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret_value_for_the_test")
    _serve(
        monkeypatch,
        {
            "pypi.org/pypi/": (200, {"info": []}),
            "/recent": (200, {"data": "nope"}),
            "/overall": (200, None),
            "/api/spaces/": (200, {"likes": 5, "runtime": {"stage": "RUNNING"}}),
            "/api/models/": (200, {"downloads": 42, "likes": 3}),
            "api.github.com": (
                200,
                {"stargazers_count": 10, "forks_count": 13, "open_issues_count": 81},
            ),
        },
    )
    monkeypatch.setattr(fetch_stats.shutil, "which", lambda name: None)

    assert fetch_stats.main(["--json"]) == 0
    out = capsys.readouterr().out
    stats = json.loads(out)
    assert stats["pypi"]["status"] == "unavailable (malformed response)"
    assert stats["hf_space"]["likes"] == 5
    assert stats["hf_model"]["downloads"] == 42
    assert stats["github"]["stars"] == 10
    assert "ghp_secret_value_for_the_test" not in out

    assert fetch_stats.main(["--markdown"]) == 0
    assert fetch_stats.main([]) == 0
    rendered = capsys.readouterr().out
    assert "unavailable (malformed response)" in rendered
    assert "ghp_secret_value_for_the_test" not in rendered
