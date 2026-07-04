"""
scripts/evaluate.py
────────────────────
Phase 4 — M17: Offline RAG Evaluation Script

Measures the quality of the KnowledgeAnchor RAG pipeline against a
curated test dataset WITHOUT calling OpenAI for evaluation (cost-free).

Metrics computed:
  ┌──────────────────────┬────────────────────────────────────────────────┐
  │ Metric               │ What it measures                               │
  ├──────────────────────┼────────────────────────────────────────────────┤
  │ Retrieval Recall     │ Does at least 1 expected source appear in       │
  │                      │ the retrieved chunks?                           │
  ├──────────────────────┼────────────────────────────────────────────────┤
  │ Answer Faithfulness  │ Does the answer contain key expected terms?     │
  │                      │ (keyword overlap heuristic)                     │
  ├──────────────────────┼────────────────────────────────────────────────┤
  │ Avg Latency          │ End-to-end query time (ms)                      │
  ├──────────────────────┼────────────────────────────────────────────────┤
  │ Avg Tokens Used      │ OpenAI token consumption per query              │
  └──────────────────────┴────────────────────────────────────────────────┘

Usage:
    # Run against a live API server (default: http://localhost:8000)
    python scripts/evaluate.py

    # Run against a custom API URL
    python scripts/evaluate.py --api-url http://localhost:8000

    # Run against Docker deployment
    python scripts/evaluate.py --api-url http://localhost/api

    # Save results to a JSON report
    python scripts/evaluate.py --output eval_report.json

Prerequisites:
    1. The API server must be running (uvicorn or docker-compose)
    2. At least one document must be indexed in the vector store
    3. pip install requests (already in requirements.txt)
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

try:
    import requests
except ImportError:
    print("ERROR: 'requests' not installed. Run: pip install requests")
    sys.exit(1)


# ── Test Dataset ──────────────────────────────────────────────────────────────
# Each entry is a test case. Adjust these to match the documents you've indexed.
# The evaluator will check:
#   - expected_sources: whether any of these filenames appear in retrieved sources
#   - expected_keywords: whether any of these terms appear in the answer

TEST_CASES = [
    {
        "id": "tc-001",
        "question": "What is KnowledgeAnchor and what does it do?",
        "expected_keywords": ["knowledge", "anchor", "document", "rag", "retrieval", "question"],
        "expected_sources": [],  # fill with actual filenames once docs are indexed
        "category": "system-overview",
    },
    {
        "id": "tc-002",
        "question": "How does hybrid search work in this system?",
        "expected_keywords": ["bm25", "vector", "semantic", "keyword", "hybrid", "retrieval", "rrf"],
        "expected_sources": [],
        "category": "technical",
    },
    {
        "id": "tc-003",
        "question": "What authentication method does the API use?",
        "expected_keywords": ["api", "key", "x-api-key", "header", "auth", "authentication"],
        "expected_sources": [],
        "category": "security",
    },
    {
        "id": "tc-004",
        "question": "How many phases does the project have?",
        "expected_keywords": ["phase", "1", "2", "3", "4"],
        "expected_sources": [],
        "category": "project",
    },
    {
        "id": "tc-005",
        "question": "What happens when I ask about something not in the documents?",
        "expected_keywords": ["cannot", "find", "information", "documents", "not"],
        "expected_sources": [],
        "category": "edge-case",
    },
]


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class TestResult:
    test_id: str
    question: str
    category: str
    status: str                    # "pass" | "fail" | "error"
    answer: str = ""
    retrieved_sources: List[str] = field(default_factory=list)
    retrieval_recall: float = 0.0  # 1.0 if any expected_source found, else 0.0
    faithfulness: float = 0.0      # fraction of expected_keywords found in answer
    latency_ms: int = 0
    tokens_used: int = 0
    error: Optional[str] = None


@dataclass
class EvalReport:
    api_url: str
    total_tests: int
    passed: int
    failed: int
    errored: int
    avg_retrieval_recall: float
    avg_faithfulness: float
    avg_latency_ms: float
    avg_tokens_used: float
    results: List[TestResult] = field(default_factory=list)


# ── Evaluator ─────────────────────────────────────────────────────────────────

class RAGEvaluator:
    def __init__(self, api_url: str, api_key: str = "") -> None:
        self.api_url = api_url.rstrip("/")
        self.headers = {}
        if api_key:
            self.headers["X-API-Key"] = api_key
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def _check_health(self) -> bool:
        """Verify the API is reachable before running tests."""
        try:
            resp = self.session.get(f"{self.api_url}/health", timeout=10)
            return resp.status_code == 200
        except Exception as exc:
            print(f"  ❌ Health check failed: {exc}")
            return False

    def _query(self, question: str) -> dict:
        """Submit a question and return the raw response dict."""
        resp = self.session.post(
            f"{self.api_url}/query",
            json={"question": question, "top_k": 5},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()

    def _compute_faithfulness(self, answer: str, keywords: List[str]) -> float:
        """Fraction of expected_keywords found (case-insensitive) in the answer."""
        if not keywords:
            return 1.0
        answer_lower = answer.lower()
        hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
        return round(hits / len(keywords), 3)

    def _compute_retrieval_recall(
        self, sources: List[str], expected: List[str]
    ) -> float:
        """1.0 if any expected source appears in retrieved sources, else 0.0."""
        if not expected:
            return 1.0  # no expectation = trivially satisfied
        sources_lower = [s.lower() for s in sources]
        for exp in expected:
            if any(exp.lower() in s for s in sources_lower):
                return 1.0
        return 0.0

    def run(self, test_cases: List[dict]) -> EvalReport:
        """Run all test cases and return an EvalReport."""
        results = []

        print(f"\n{'='*60}")
        print(f"  KnowledgeAnchor RAG Evaluation")
        print(f"  API: {self.api_url}")
        print(f"  Test cases: {len(test_cases)}")
        print(f"{'='*60}\n")

        # Health check
        print("Checking API health…")
        if not self._check_health():
            print("\n  ⚠️  API is not healthy. Make sure the server is running.\n")
            sys.exit(1)
        print("  ✅ API is healthy\n")

        for tc in test_cases:
            tid = tc["id"]
            question = tc["question"]
            expected_kws = tc.get("expected_keywords", [])
            expected_srcs = tc.get("expected_sources", [])
            category = tc.get("category", "general")

            print(f"  [{tid}] {question[:70]}")

            try:
                start = time.monotonic()
                data = self._query(question)
                latency_ms = int((time.monotonic() - start) * 1000)

                answer = data.get("answer", "")
                sources = [
                    s.get("metadata", {}).get("source", "")
                    for s in data.get("sources", [])
                ]
                tokens_used = data.get("tokens_used", 0)

                recall = self._compute_retrieval_recall(sources, expected_srcs)
                faithfulness = self._compute_faithfulness(answer, expected_kws)

                # A test passes if faithfulness >= 0.3 (at least 30% keywords match)
                passed = faithfulness >= 0.3

                result = TestResult(
                    test_id=tid,
                    question=question,
                    category=category,
                    status="pass" if passed else "fail",
                    answer=answer[:300],  # truncate for report
                    retrieved_sources=sources,
                    retrieval_recall=recall,
                    faithfulness=faithfulness,
                    latency_ms=latency_ms,
                    tokens_used=tokens_used,
                )
                icon = "✅" if passed else "⚠️ "
                print(
                    f"       {icon} faithfulness={faithfulness:.0%}  "
                    f"recall={recall:.0%}  latency={latency_ms}ms  "
                    f"tokens={tokens_used}"
                )

            except Exception as exc:
                result = TestResult(
                    test_id=tid,
                    question=question,
                    category=category,
                    status="error",
                    error=str(exc),
                )
                print(f"       ❌ ERROR: {exc}")

            results.append(result)

        # ── Aggregate metrics ──────────────────────────────────────────────────
        passed = [r for r in results if r.status == "pass"]
        failed = [r for r in results if r.status == "fail"]
        errored = [r for r in results if r.status == "error"]
        valid = [r for r in results if r.status in ("pass", "fail")]

        def avg(lst):
            return round(sum(lst) / len(lst), 3) if lst else 0.0

        report = EvalReport(
            api_url=self.api_url,
            total_tests=len(results),
            passed=len(passed),
            failed=len(failed),
            errored=len(errored),
            avg_retrieval_recall=avg([r.retrieval_recall for r in valid]),
            avg_faithfulness=avg([r.faithfulness for r in valid]),
            avg_latency_ms=avg([r.latency_ms for r in valid]),
            avg_tokens_used=avg([r.tokens_used for r in valid]),
            results=results,
        )

        # ── Print summary ──────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print("  EVALUATION SUMMARY")
        print(f"{'='*60}")
        print(f"  Total tests    : {report.total_tests}")
        print(f"  ✅ Passed      : {report.passed}")
        print(f"  ⚠️  Failed      : {report.failed}")
        print(f"  ❌ Errored     : {report.errored}")
        print(f"  ─────────────────────────────────────────")
        print(f"  Avg Faithfulness  : {report.avg_faithfulness:.1%}")
        print(f"  Avg Recall        : {report.avg_retrieval_recall:.1%}")
        print(f"  Avg Latency       : {report.avg_latency_ms:.0f} ms")
        print(f"  Avg Tokens/Query  : {report.avg_tokens_used:.0f}")
        print(f"{'='*60}\n")

        return report


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate KnowledgeAnchor RAG quality against a test dataset."
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Base URL of the running API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="X-API-Key header value (leave empty if auth is disabled)",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional: path to save the JSON report (e.g. eval_report.json)",
    )
    args = parser.parse_args()

    evaluator = RAGEvaluator(api_url=args.api_url, api_key=args.api_key)
    report = evaluator.run(TEST_CASES)

    if args.output:
        report_dict = asdict(report)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2, ensure_ascii=False)
        print(f"  📄 Report saved to: {args.output}\n")


if __name__ == "__main__":
    main()
