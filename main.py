import os
import json
import re
from datetime import date, datetime
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

AIPIPE_TOKEN = os.environ.get("AIPIPE_TOKEN", "")
AIPIPE_BASE_URL = os.environ.get("AIPIPE_BASE_URL", "https://aipipe.org/openai/v1")
MODEL = os.environ.get("MODEL", "gpt-4o-mini")

app = FastAPI(title="Dynamic Schema Extraction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Note: we intentionally accept the raw request body via `Request` rather than a
# Pydantic model, since a field literally named "schema" collides with Pydantic's
# reserved BaseModel.schema attribute and causes alias headaches across versions.


SYSTEM_PROMPT_TEMPLATE = """You are a precise structured-data extraction engine.
You will be given raw text and a JSON schema describing field names and their types
(one of: "string", "integer", "float", "date", "boolean").

Extract the fields from the text according to the schema and return ONLY a raw JSON
object as your entire response (no markdown fences, no explanation, no extra text).

Rules:
- Return EXACTLY the keys present in the schema — no extra keys, no missing keys.
- If a field's value cannot be found in the text, use JSON null for it.
- Dates must be formatted as ISO YYYY-MM-DD strings.
- Fields typed "integer" or "float" must be JSON numbers, not strings.
- Fields typed "boolean" must be JSON true/false, not strings.
- Fields typed "string" must be plain JSON strings.

Schema:
{schema_json}
"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _coerce(value: Any, type_name: str) -> Any:
    if value is None:
        return None
    type_name = (type_name or "").lower()
    try:
        if type_name == "integer":
            if isinstance(value, str):
                value = re.sub(r"[^\d\-]", "", value)
                if value == "":
                    return None
            return int(float(value))
        if type_name == "float":
            if isinstance(value, str):
                value = re.sub(r"[^\d.\-]", "", value)
                if value == "":
                    return None
            return float(value)
        if type_name == "boolean":
            if isinstance(value, str):
                return value.strip().lower() in ("true", "yes", "1")
            return bool(value)
        if type_name == "date":
            if isinstance(value, str):
                # Already ISO?
                if re.match(r"^\d{4}-\d{2}-\d{2}$", value):
                    return value
                for fmt in ("%d %B %Y", "%d %b %Y", "%B %d, %Y", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d"):
                    try:
                        return datetime.strptime(value, fmt).date().isoformat()
                    except ValueError:
                        continue
            return value
        # string / default
        return str(value) if not isinstance(value, str) else value
    except (ValueError, TypeError):
        return None


@app.post("/dynamic-extract")
async def dynamic_extract(request: Request):
    if not AIPIPE_TOKEN:
        raise HTTPException(status_code=500, detail="Server misconfigured: AIPIPE_TOKEN not set")

    body_json = await request.json()
    text = body_json.get("text")
    field_schema = body_json.get("schema")

    if text is None or field_schema is None:
        raise HTTPException(status_code=400, detail="Request must include 'text' and 'schema'")

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(schema_json=json.dumps(field_schema, indent=2))

    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }

    headers = {
        "Authorization": f"Bearer {AIPIPE_TOKEN}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=60) as client:
        try:
            resp = await client.post(
                f"{AIPIPE_BASE_URL}/chat/completions", json=body, headers=headers
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=502, detail=f"Upstream error: {e.response.status_code} {e.response.text}"
            )
        except httpx.RequestError as e:
            raise HTTPException(status_code=502, detail=f"Upstream request failed: {e}")

    data = resp.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, AttributeError):
        raise HTTPException(status_code=502, detail=f"Unexpected upstream response: {data}")

    try:
        extracted = _extract_json(content)
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail=f"Model did not return valid JSON: {content}")

    # Enforce exactly the schema's keys, correct types, null for missing
    result = {}
    for field_name, type_name in field_schema.items():
        raw_val = extracted.get(field_name, None)
        result[field_name] = _coerce(raw_val, type_name)

    return result


@app.get("/")
async def root():
    return {"status": "ok", "message": "Dynamic Schema Extraction API is running"}


@app.get("/health")
async def health():
    return {"status": "healthy"}
