"""Rank visible qualitative evidence using local word embeddings and term specificity."""

import atexit
import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


STOP = set(
    "a an are as at be by can could do does each for from has have how i if in into is it its of on one or our should than that the their these they this those to use using was we what when where which who will with would".split()
)


def words(text):
    return [
        t for t in re.findall(r"[a-z]+_[0-9]+|[a-z]+", text.casefold()) if t not in STOP
    ]


class LocalRanker:
    def __init__(self):
        self.worker = None
        self.available = (
            platform.system() == "Darwin"
            and shutil.which("swift")
            and os.getenv("ORCHESTRATE_EMBEDDINGS", "auto") != "off"
        )
        atexit.register(self.close)

    def close(self):
        if self.worker is not None:
            try:
                self.worker.stdin.close()
            except BrokenPipeError:
                pass
            self.worker.wait()
            self.worker = None

    def similarities(self, query, documents):
        if self.available:
            try:
                if self.worker is None:
                    cmd = [
                        "swift",
                        "-module-cache-path",
                        str(Path(tempfile.gettempdir()) / "orchestrate-nlp-cache"),
                        str(Path(__file__).with_name("evidence_embedding.swift")),
                    ]
                    self.worker = subprocess.Popen(
                        cmd,
                        text=True,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                    )
                self.worker.stdin.write(
                    json.dumps({"query": query, "documents": documents}) + "\n"
                )
                self.worker.stdin.flush()
                result = json.loads(self.worker.stdout.readline())
                if len(result["scores"]) != len(documents):
                    raise ValueError("wrong score count")
                return (
                    result["scores"],
                    f"Apple NaturalLanguage English word embeddings, revision {result['revision']} ({result['dimensions']} dimensions)",
                    result["lookups"],
                )
            except (OSError, KeyError, ValueError, BrokenPipeError):
                self.available = False
        return [0.0] * len(documents), "lexical retrieval", 0


RANKER = LocalRanker()


def retrieve_notes(evidence, allocation):
    """Retrieve the text that explains a booking, experiment or measurement rule."""
    notes = []

    def add(source, category, text):
        if text and (source, category, text) not in notes:
            notes.append((source, category, text))

    chosen = {r["ad_variant_id"] for r in allocation["allocations"]}
    for r in evidence["ads"]:
        if r["ad_id"] in chosen:
            add(r["ad_id"], "funded creative", r["ad_copy"])
    for r in evidence.get("peer_ads", []):
        add(r["ad_id"], "peer creative", r["ad_copy"])
    active = {}
    for r in sorted(
        evidence["ad_limits"], key=lambda row: (row["effective_on"], row["reported_on"])
    ):
        active[(r["scope_id"], r["ad_id"])] = r
    for r in active.values():
        add(r["limit_id"], "booking condition", r["reason"])
    for r in evidence["ab_tests"]:
        add(r["comparison_id"], "experiment design", r["assignment_method"])
    for r in evidence["outcome_reports"]:
        add(r["report_id"], "outcome definition", r.get("measurement_definition"))
    if not notes:
        return [], {"model": "no qualitative records", "calls": 0, "ranked": []}

    query = words(evidence["request"]["question"])
    docs = [words(n[2]) for n in notes]
    similarities, model, lookups = RANKER.similarities(query, docs)
    frequencies = Counter(t for doc in docs for t in set(doc))
    q = set(query)

    def lexical(tokens):
        common = q.intersection(tokens)
        return sum(
            math.log(1 + (len(docs) + 1) / (frequencies[t] + 1)) for t in common
        ) / max(1, math.sqrt(len(set(tokens))))

    scores = [lexical(doc) for doc in docs]
    scale = max(scores) or 1
    ranked = sorted(
        range(len(notes)), key=lambda i: -(scores[i] / scale + similarities[i])
    )
    selected = []
    categories = set()
    for i in ranked:
        source, category, value = notes[i]
        if category in categories or scores[i] == 0 and similarities[i] < 0.3:
            continue
        categories.add(category)
        selected.append(
            {
                "source_id": source,
                "category": category,
                "text": value,
                "similarity": round(similarities[i], 5),
                "lexical": round(scores[i], 5),
            }
        )
        if len(selected) == 3:
            break
    return selected, {
        "model": model,
        "calls": int(model.startswith("Apple")),
        "word_vector_lookups": lookups,
        "records_considered": len(notes),
        "ranked": selected,
    }
