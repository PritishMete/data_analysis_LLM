"""Optional wording clarification through a configured Workers Free account."""
import json
import os
import re
from urllib.error import URLError
from urllib.request import Request, urlopen


def _credentials():
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
    token = os.getenv("CLOUDFLARE_AI_TOKEN")
    if os.getenv("LEARNER_WORKERS_FREE_ENABLED") != "1" or not token or not re.fullmatch("[a-fA-F0-9]{32}", account):
        return None
    return account, token


def _valid_plan(value, fields):
    if not isinstance(value, dict) or value.get("operation") not in {"filter", "aggregate", "rank", "trend"}:
        return False
    allowed = set(fields)
    for key in ("column", "group_by"):
        if value.get(key) is not None and value[key] not in allowed:
            return False
    where = value.get("where")
    if where is not None and (not isinstance(where, dict) or where.get("column") not in allowed or where.get("operator") not in {"eq", "ne", "gt", "gte", "lt", "lte", "contains"}):
        return False
    operation = value["operation"]
    if operation == "filter":
        return value.get("column") in allowed and value.get("operator") in {"eq", "ne", "gt", "gte", "lt", "lte", "contains"} and "value" in value
    if operation == "rank":
        return value.get("column") in allowed and value.get("direction") in {"asc", "desc"} and type(value.get("limit")) is int and 1 <= value["limit"] <= 100
    return value.get("column") in allowed and value.get("group_by") in allowed and value.get("function") in {"sum", "mean", "count", "min", "max"} and (operation != "trend" or value.get("frequency") == "month")


def plan(question, domain, fields):
    credentials = _credentials()
    if credentials is None or not question or len(question) > 500:
        return None
    account, token = credentials
    model = os.getenv("CLOUDFLARE_AI_MODEL", "@cf/meta/llama-3.1-8b-instruct-fast")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
    instruction = (
        f"Convert the {domain} analytics question into one JSON query plan. "
        f"Allowed columns: {json.dumps(fields)}. Operations: filter, aggregate, rank, trend. "
        "Use only allowed columns. Filter keys: operation,column,operator,value. "
        "Aggregate keys: operation,group_by,column,function. Rank keys: operation,column,direction,limit and optional where. "
        "Trend is aggregate plus frequency=month. Return JSON only. Correct typos but preserve literal values."
    )
    body = {
        "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": question}],
        "response_format": {"type": "json_object"}, "temperature": 0, "max_tokens": 180,
    }
    request = Request(url, json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urlopen(request, timeout=12) as response:
            value = json.load(response)["result"]["response"]
        if isinstance(value, str):
            value = json.loads(value)
    except (URLError, TimeoutError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return value if _valid_plan(value, fields) else None


def clarify(question, domain):
    credentials = _credentials()
    if credentials is None:
        return None
    account, token = credentials
    if len(question) > 500:
        return None
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/meta/llama-3.2-3b-instruct"
    instruction = (f"Rewrite this {domain} analytics question in clear English. Correct typos. "
                   "Preserve every value, filter, unit and requested operation. Return only the question.")
    body = {"messages": [{"role": "system", "content": instruction},
                         {"role": "user", "content": question}], "max_tokens": 128}
    request = Request(url, json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urlopen(request, timeout=8) as response:
            data = json.load(response)
        answer = data["result"]["response"].strip()
    except (URLError, TimeoutError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not answer or len(answer) > 500 or re.findall(r"\d+(?:\.\d+)?", question) != re.findall(r"\d+(?:\.\d+)?", answer):
        return None
    return answer
