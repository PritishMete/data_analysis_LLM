import io
import json

import pandas as pd

from insight_learning import clarification
from insight_learning import query_lab


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_cloudflare_plan_accepts_valid_repository_columns(monkeypatch):
    payload = {"result": {"response": {
        "operation": "rank", "column": "rating", "direction": "desc", "limit": 5,
        "where": {"column": "city", "operator": "eq", "value": "Kolkata"},
    }}}
    monkeypatch.setenv("LEARNER_WORKERS_FREE_ENABLED", "1")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a" * 32)
    monkeypatch.setenv("CLOUDFLARE_AI_TOKEN", "secret")
    monkeypatch.setattr(clarification, "urlopen", lambda *_args, **_kwargs: _Response(json.dumps(payload).encode()))

    plan = clarification.plan("top 5 restaurants in Kolkata", "restaurant", ["name", "city", "rating"])

    assert plan == payload["result"]["response"]


def test_cloudflare_plan_rejects_unknown_columns(monkeypatch):
    payload = {"result": {"response": {"operation": "filter", "column": "password", "operator": "eq", "value": "x"}}}
    monkeypatch.setenv("LEARNER_WORKERS_FREE_ENABLED", "1")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "b" * 32)
    monkeypatch.setenv("CLOUDFLARE_AI_TOKEN", "secret")
    monkeypatch.setattr(clarification, "urlopen", lambda *_args, **_kwargs: _Response(json.dumps(payload).encode()))

    assert clarification.plan("show secrets", "finance", ["Date", "Amount"]) is None


def test_query_lab_uses_cloudflare_plan_when_local_adapters_are_disabled(monkeypatch):
    frame = pd.DataFrame({"Category": ["Food", "Travel", "Food"], "Amount": [10, 25, 15]})
    monkeypatch.setenv("LEARNER_ADAPTERS_ENABLED", "false")
    monkeypatch.setattr(query_lab, "cloudflare_plan", lambda *_args: {
        "operation": "aggregate", "group_by": "Category", "column": "Amount", "function": "sum",
    })
    monkeypatch.setattr(query_lab, "adapter", lambda *_args: (_ for _ in ()).throw(AssertionError("local model loaded")))

    result = query_lab.query("finance", "totl spend by catgory", frame)

    assert result["result"] == [{"Category": "Food", "Amount": 25}, {"Category": "Travel", "Amount": 25}]
    assert result["model_version"] == "cloudflare-workers-ai"


def test_cloudflare_filters_support_contains_and_not_equal(monkeypatch):
    frame = pd.DataFrame({"Category": ["Food delivery", "Travel", "Food market"], "Amount": [10, 25, 15]})
    monkeypatch.setenv("LEARNER_ADAPTERS_ENABLED", "false")
    plans = iter([
        {"operation": "filter", "column": "Category", "operator": "contains", "value": "food"},
        {"operation": "filter", "column": "Category", "operator": "ne", "value": "Travel"},
    ])
    monkeypatch.setattr(query_lab, "cloudflare_plan", lambda *_args: next(plans))

    contains = query_lab.query("finance", "food entries", frame)
    not_travel = query_lab.query("finance", "non travel entries", frame)

    assert [row["Amount"] for row in contains["result"]] == [10, 15]
    assert [row["Amount"] for row in not_travel["result"]] == [10, 15]


def test_cloudflare_plan_rejects_boolean_rank_limit(monkeypatch):
    payload = {"result": {"response": {"operation": "rank", "column": "rating", "direction": "desc", "limit": True}}}
    monkeypatch.setenv("LEARNER_WORKERS_FREE_ENABLED", "1")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "c" * 32)
    monkeypatch.setenv("CLOUDFLARE_AI_TOKEN", "secret")
    monkeypatch.setattr(clarification, "urlopen", lambda *_args, **_kwargs: _Response(json.dumps(payload).encode()))

    assert clarification.plan("top restaurants", "restaurant", ["name", "rating"]) is None
