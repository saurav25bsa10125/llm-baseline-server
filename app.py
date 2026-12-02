import os
import threading
import time
import uuid

import requests
from flask import Flask, jsonify, request
from requests.adapters import HTTPAdapter

from search_provider import SearchProvider

app = Flask(__name__)

# Load environment variables from .env if available (local development only)
def load_env_file():
    for env_path in [".env", "../.env", "../../.env"]:
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        if k.strip() not in os.environ:
                            os.environ[k.strip()] = v.strip()
            break

load_env_file()

# Process/worker boot identity for cold-start detection
BOOT_ID = uuid.uuid4().hex[:12]
BOOT_PERF = time.perf_counter()
_SEQ_LOCK = threading.Lock()
_REQUEST_SEQ = 0

# Persistent connection pool for upstream Groq API calls (parity with Worker fetch)
_LLM_SESSION = requests.Session()
_LLM_ADAPTER = HTTPAdapter(pool_connections=32, pool_maxsize=32)
_LLM_SESSION.mount("https://", _LLM_ADAPTER)

MODEL_NAME = "openai/gpt-oss-20b"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_TOKENS = 256

SYSTEM_PROMPT_SEARCH = (
    "You are a research assistant performing grounded AI web search. "
    "Answer the user query accurately in plain text based strictly on the provided search results. "
    "Do not call any tools, functions, or browser actions. "
    "Cite sources inline using numbered brackets matching the source id (e.g., [1], [2]). "
    "If sources disagree or information is incomplete, explicitly note that sources differ. "
    "Do not fabricate URLs or cite numbers not present in the search context.\n\n"
    "SEARCH RESULTS:\n"
)


def next_request_seq():
    global _REQUEST_SEQ
    with _SEQ_LOCK:
        _REQUEST_SEQ += 1
        return _REQUEST_SEQ


def get_region():
    return (
        os.environ.get("RENDER_REGION")
        or os.environ.get("SERVER_REGION")
        or "local"
    )


def get_plan():
    return os.environ.get("RENDER_PLAN") or os.environ.get("SERVER_PLAN") or "local"


def get_api_key():
    return os.environ.get("GROQ_API_KEY", "").strip()


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["X-Boot-Id"] = BOOT_ID
    response.headers["X-Server-Region"] = get_region()
    return response


@app.route("/health", methods=["GET", "OPTIONS"])
def health():
    if request.method == "OPTIONS":
        return "", 204
    seq = next_request_seq()
    uptime_ms = round((time.perf_counter() - BOOT_PERF) * 1000, 3)
    return jsonify({
        "status": "ok",
        "service": "baseline",
        "configured": bool(get_api_key()),
        "capabilities": ["DIRECT_LLM", "WEB_SEARCH_LLM"],
        "strict_parity": True,
        "region_colo": get_region(),
        "plan": get_plan(),
        "boot_id": BOOT_ID,
        "request_seq": seq,
        "cold_start": seq == 1,
        "instance_uptime_ms": uptime_ms,
        "model": MODEL_NAME,
    }), 200


@app.route("/", methods=["GET", "OPTIONS"])
def root():
    if request.method == "OPTIONS":
        return "", 204
    return jsonify({
        "status": "ok",
        "service": "baseline",
        "endpoints": ["/health", "/generate", "/infer", "/search"],
        "region_colo": get_region(),
        "plan": get_plan(),
    }), 200


@app.route("/search", methods=["POST", "OPTIONS"])
def search_endpoint():
    if request.method == "OPTIONS":
        return "", 204
    data = request.get_json(silent=True) or {}
    query = data.get("query") or data.get("prompt", "")
    backend = data.get("search_backend", "wikipedia_api")
    if not query:
        return jsonify({"error": "Missing 'query' parameter"}), 400

    t0 = time.perf_counter()
    results, search_status = SearchProvider.search(query, max_results=3, backend=backend)
    ms = round((time.perf_counter() - t0) * 1000, 3)
    return jsonify({
        "query": query,
        "results": results,
        "count": len(results),
        "search_backend": backend,
        "search_status": search_status,
        "search_latency_ms": ms,
        "region_colo": get_region(),
    }), 200


@app.route("/generate", methods=["POST", "OPTIONS"])
@app.route("/infer", methods=["POST", "OPTIONS"])
def generate():
    if request.method == "OPTIONS":
        return "", 204

    overall_t0 = time.perf_counter()
    seq = next_request_seq()
    cold_start = seq == 1
    uptime_ms = round((overall_t0 - BOOT_PERF) * 1000, 3)
    region = get_region()

    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt") or data.get("message") or data.get("content")
    mode = (data.get("mode") or data.get("workload") or "DIRECT_LLM").upper()
    is_web_search = mode in ["WEB_SEARCH", "WEB_SEARCH_LLM", "SEARCH"]
    search_backend = data.get("search_backend", "wikipedia_api")

    temperature = data.get("temperature", DEFAULT_TEMPERATURE)
    top_p = data.get("top_p", DEFAULT_TOP_P)
    max_tokens = data.get("max_tokens", DEFAULT_MAX_TOKENS)

    if not prompt:
        return jsonify({"error": "Missing 'prompt' in request body"}), 400

    api_key = get_api_key()
    if not api_key:
        return jsonify({"error": "GROQ_API_KEY is not configured on Baseline server"}), 500

    sources = []
    search_status = "skipped"
    search_latency_ms = 0.0

    # 1. Web Search Execution (parallel 2-stage parity)
    if is_web_search:
        s_t0 = time.perf_counter()
        sources, search_status = SearchProvider.search(
            prompt, max_results=3, backend=search_backend
        )
        search_latency_ms = round((time.perf_counter() - s_t0) * 1000, 3)

        if not sources:
            server_total_ms = round((time.perf_counter() - overall_t0) * 1000, 3)
            overhead_ms = round(max(0.0, server_total_ms - search_latency_ms), 3)
            resp = jsonify({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "No reliable search results were found for your query. Try refining or rephrasing your search terms."
                    },
                    "finish_reason": "stop"
                }],
                "workload": "WEB_SEARCH_LLM",
                "sources": [],
                "search_status": search_status,
                "search_latency_ms": search_latency_ms,
                "llm_latency_ms": 0.0,
                "server_total_ms": server_total_ms,
                "server_overhead_ms": overhead_ms,
                "total_latency_ms": server_total_ms,
                "architecture": "Baseline Flask Server",
                "region_colo": region,
                "plan": get_plan(),
                "boot_id": BOOT_ID,
                "request_seq": seq,
                "cold_start": cold_start,
                "instance_uptime_ms": uptime_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            })
            resp.headers["X-Cold-Start"] = str(cold_start).lower()
            resp.headers["X-Request-Seq"] = str(seq)
            resp.headers["X-Search-Latency-Ms"] = str(search_latency_ms)
            resp.headers["X-LLM-Latency-Ms"] = "0"
            resp.headers["X-Server-Total-Ms"] = str(server_total_ms)
            return resp, 200

        sources_text = "\n\n".join([
            f"[{s['id']}] Title: {s['title']}\nURL: {s['url']}\nDomain: {s['domain']}\nSnippet: {s['snippet']}"
            for s in sources
        ])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_SEARCH + sources_text},
            {"role": "user", "content": prompt},
        ]
    else:
        messages = [{"role": "user", "content": prompt}]

    # 2. Query LLM with identical model & deterministic generation params
    llm_t0 = time.perf_counter()
    try:
        response = _LLM_SESSION.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL_NAME,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            },
            timeout=30,
        )
        llm_latency_ms = round((time.perf_counter() - llm_t0) * 1000, 3)
        server_total_ms = round((time.perf_counter() - overall_t0) * 1000, 3)
        overhead_ms = round(max(0.0, server_total_ms - search_latency_ms - llm_latency_ms), 3)

        if not response.ok:
            return jsonify({
                "error": f"Upstream LLM error: HTTP {response.status_code}",
                "details": response.text,
                "search_status": search_status,
                "search_latency_ms": search_latency_ms,
                "llm_latency_ms": llm_latency_ms,
                "server_total_ms": server_total_ms,
                "region_colo": region,
                "cold_start": cold_start,
                "boot_id": BOOT_ID,
                "request_seq": seq,
            }), response.status_code

        res_data = response.json()
        usage = res_data.get("usage") or {}
        res_data["workload"] = "WEB_SEARCH_LLM" if is_web_search else "DIRECT_LLM"
        res_data["sources"] = sources
        res_data["search_status"] = search_status
        res_data["search_latency_ms"] = search_latency_ms
        res_data["llm_latency_ms"] = llm_latency_ms
        res_data["server_total_ms"] = server_total_ms
        res_data["server_overhead_ms"] = overhead_ms
        res_data["total_latency_ms"] = server_total_ms
        res_data["architecture"] = "Baseline Flask Server"
        res_data["region_colo"] = region
        res_data["plan"] = get_plan()
        res_data["boot_id"] = BOOT_ID
        res_data["request_seq"] = seq
        res_data["cold_start"] = cold_start
        res_data["instance_uptime_ms"] = uptime_ms
        res_data["prompt_tokens"] = usage.get("prompt_tokens", 0)
        res_data["completion_tokens"] = usage.get("completion_tokens", 0)
        res_data["total_tokens"] = usage.get("total_tokens", 0)
        res_data["model_params"] = {
            "model": MODEL_NAME,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        resp = jsonify(res_data)
        resp.headers["X-Cold-Start"] = str(cold_start).lower()
        resp.headers["X-Request-Seq"] = str(seq)
        resp.headers["X-Search-Latency-Ms"] = str(search_latency_ms)
        resp.headers["X-LLM-Latency-Ms"] = str(llm_latency_ms)
        resp.headers["X-Server-Total-Ms"] = str(server_total_ms)
        return resp, 200

    except requests.exceptions.RequestException as e:
        return jsonify({
            "error": f"Upstream connection failure: {str(e)}",
            "region_colo": region,
            "cold_start": cold_start,
            "boot_id": BOOT_ID,
            "request_seq": seq,
        }), 502


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
