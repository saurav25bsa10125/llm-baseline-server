import io
import os
import sys
from unittest.mock import patch

# Ensure utf-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Load local .dev.vars key if GROQ_API_KEY is not set in environment for local test execution
if not os.environ.get("GROQ_API_KEY"):
    dev_vars = os.path.join(os.path.dirname(__file__), "..", "llm-worker", ".dev.vars")
    if os.path.exists(dev_vars):
        with open(dev_vars, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("GROQ_API_KEY="):
                    os.environ["GROQ_API_KEY"] = line.split("=", 1)[1].strip()
                    break

from app import app  # noqa: E402

client = app.test_client()

print("=====================================================")
print(" RUNNING COMPLETE AI CHAT + WEB SEARCH TEST SUITE")
print("=====================================================")

# --- Test 1: Health & Telemetry ---
print("\n[Test 1] Health & Parity Metadata...")
res_h = client.get("/health")
dh = res_h.get_json()
assert res_h.status_code == 200 and dh.get("strict_parity") is True
assert "cold_start" in dh and "boot_id" in dh and "region_colo" in dh
print("Health ok:", dh["boot_id"], "cold_start=", dh["cold_start"], "region=", dh["region_colo"])

# --- Test 2: AI Chat (Direct LLM) ---
print("\n[Test 2] AI Chat (Direct LLM)...")
res1 = client.post("/generate", json={"prompt": "What is serverless computing?", "workload": "DIRECT_LLM"})
print("Status:", res1.status_code)
d1 = res1.get_json()
print("Workload:", d1.get("workload"), "| Tokens:", d1.get("total_tokens"))
assert res1.status_code == 200 and d1.get("workload") == "DIRECT_LLM"
assert d1.get("model_params", {}).get("temperature") == 0.0

# --- Test 3: Web Search (Live Web Search + Grounded Citations) ---
print("\n[Test 3] Web Search (Grounded Citations)...")
res2 = client.post(
    "/generate",
    json={"prompt": "What are the latest developments in serverless computing?", "workload": "WEB_SEARCH_LLM"},
)
print("Status:", res2.status_code)
d2 = res2.get_json()
print("Workload:", d2.get("workload"), "| Search Status:", d2.get("search_status"))
print("Search Latency:", d2.get("search_latency_ms"), "ms | LLM Latency:", d2.get("llm_latency_ms"), "ms")
assert res2.status_code == 200
assert "search_latency_ms" in d2 and "server_total_ms" in d2

# --- Test 4: Web Search Zero-Results Fallback ---
print("\n[Test 4] Web Search zero-results handling...")
with patch("search_provider.SearchProvider.search", return_value=([], "empty_results")):
    res3 = client.post("/generate", json={"prompt": "some unsearchable query", "workload": "WEB_SEARCH_LLM"})
    print("Status:", res3.status_code)
    d3 = res3.get_json()
    print("Response message:", d3.get("choices", [{}])[0].get("message", {}).get("content", ""))
    assert res3.status_code == 200 and "No reliable search results were found" in d3.get("choices", [{}])[0].get("message", {}).get("content", "")

# --- Test 5: Search API standalone endpoint ---
print("\n[Test 5] Direct Search API Endpoint (/search)...")
res4 = client.post("/search", json={"query": "Cloudflare Workers AI"})
print("Status:", res4.status_code)
d4 = res4.get_json()
print("Found:", d4.get("count"), "results in", d4.get("search_latency_ms"), "ms | status:", d4.get("search_status"))
assert res4.status_code == 200 and "search_status" in d4

print("\n=====================================================")
print(" ALL 5 TEST SUITE TESTS PASSED!")
print("=====================================================")
