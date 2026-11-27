
"""RAG-based analysis: extraction, comparison, methodology diff, research gaps and Q&A."""

import json

import config
import llm
from store import PaperStore


def _context(chunks, max_chars=None):
    """Build context from chunks while preserving page numbers."""

    if max_chars is None:
        max_chars = config.MAX_CONTEXT_CHARS

    output = []
    total = 0

    for chunk in chunks:
        piece = f"[p.{chunk['page']}]\n{chunk['text']}"

        remaining = max_chars - total

        if remaining <= 0:
            break

        if len(piece) > remaining:
            if remaining > 100:
                output.append(piece[:remaining])
            break

        output.append(piece)
        total += len(piece)

    return "\n\n".join(output)


# ---------------------------------------------------------
# EXTRACTION QUERIES
# ---------------------------------------------------------

EXTRACT_QUERIES = [
    "paper title authors publication year abstract",
    "research objectives aims questions contributions",
    "methodology approach model architecture algorithm",
    "datasets experimental setup evaluation metrics",
    "results findings performance conclusions",
    "limitations weaknesses future work"
]


# ---------------------------------------------------------
# PAPER INFORMATION EXTRACTION
# ---------------------------------------------------------

def extract_paper_info(store: PaperStore, pid: str) -> dict:
    """Extract structured information from one research paper."""

    paper = store.papers[pid]

    # Retrieve only 2 chunks per query to reduce context.
    retrieved = store.retrieve_multi(
        pid,
        EXTRACT_QUERIES,
        k=2
    )

    # The first two pages often contain the title, authors and abstract.
    first_pages = [
        chunk for chunk in paper["chunks"]
        if chunk["page"] <= 2
    ]

    # Keep first-page chunks separate from retrieved chunks.
    first_context = _context(first_pages, max_chars=2500)

    first_ids = {
        (chunk["page"], chunk["text"])
        for chunk in first_pages
    }

    remaining_chunks = [
        chunk for chunk in retrieved
        if (chunk["page"], chunk["text"]) not in first_ids
    ]

    remaining_context = _context(
        remaining_chunks,
        max_chars=max(1000, config.MAX_CONTEXT_CHARS - len(first_context))
    )

    context = first_context + "\n\n" + remaining_context

    prompt = f"""
You are an academic research paper analyst.

Read the supplied research paper excerpts and extract accurate information.

Return ONLY a valid JSON object with these exact keys:

{{
    "title": "Full paper title",
    "authors": "Author names",
    "year": "Publication year",
    "objectives": [
        "Research objective"
    ],
    "methodology": {{
        "approach": "Research approach",
        "data": "Datasets or data sources",
        "tools_or_models": [
            "Tools or models"
        ],
        "evaluation": "Evaluation metrics"
    }},
    "findings": [
        "Important findings"
    ],
    "limitations": [
        "Research limitations"
    ],
    "future_work": [
        "Future research directions"
    ]
}}

RULES:

1. Check the first pages carefully for the title and authors.
2. Look for the publication year near the title or publication details.
3. Do not confuse cited authors with the paper authors.
4. Do not invent missing information.
5. Use "Not stated" if information cannot be found.
6. Return lists for objectives, findings, limitations and future work.
7. Return valid JSON only.

RESEARCH PAPER EXCERPTS:

{context}
"""

    info = llm.generate_json(prompt)

    # Validate and fill missing fields.
    if not isinstance(info, dict):
        raise ValueError("The AI returned an invalid paper information format.")

    defaults = {
        "title": "Not stated",
        "authors": "Not stated",
        "year": "Not stated",
        "objectives": [],
        "methodology": {},
        "findings": [],
        "limitations": [],
        "future_work": []
    }

    for key, value in defaults.items():
        info.setdefault(key, value)

    if not isinstance(info["methodology"], dict):
        info["methodology"] = {
            "approach": str(info["methodology"]),
            "data": "Not stated",
            "tools_or_models": [],
            "evaluation": "Not stated"
        }

    store.papers[pid]["info"] = info

    return info


# ---------------------------------------------------------
# METHODOLOGY DIFFERENCE
# ---------------------------------------------------------

def methodology_diff(store: PaperStore, pid_a: str, pid_b: str) -> dict:
    """Compare methodologies of two research papers."""

    queries = [
        "methodology research approach",
        "model architecture algorithm technique",
        "datasets experimental setup",
        "training procedure",
        "evaluation metrics baselines"
    ]

    ctx_a = _context(
        store.retrieve_multi(pid_a, queries, k=2),
        max_chars=3000
    )

    ctx_b = _context(
        store.retrieve_multi(pid_b, queries, k=2),
        max_chars=3000
    )

    prompt = f"""
You are a senior academic researcher.

Compare the methodologies of these two papers.

Return ONLY valid JSON:

{{
    "summary": "3-4 sentence comparison",
    "differences": [
        {{
            "aspect": "Research aspect",
            "paper_a": "Paper A approach",
            "paper_b": "Paper B approach",
            "why_it_matters": "Why the difference matters"
        }}
    ],
    "similarities": [],
    "strengths_a": [],
    "strengths_b": [],
    "comparability_note": "Can their results be fairly compared?"
}}

PAPER A: {store.label(pid_a)}

{ctx_a}

PAPER B: {store.label(pid_b)}

{ctx_b}

Use only the supplied excerpts. Do not invent details.
"""

    return llm.generate_json(prompt)


# ---------------------------------------------------------
# PAPER COMPARISON
# ---------------------------------------------------------

def compare_papers(store: PaperStore, pids: list[str]) -> dict:
    """Compare structured information from multiple papers."""

    infos = {
        store.label(pid): store.papers[pid].get("info") or {}
        for pid in pids
    }

    prompt = f"""
Compare the following research papers.

Return ONLY valid JSON:

{{
    "table": [
        {{
            "dimension": "Objective",
            "values": {{
                "Paper A": "Description",
                "Paper B": "Description"
            }}
        }}
    ],
    "overall": "3-5 sentence overall comparison"
}}

Compare these dimensions:

- Objective
- Approach
- Data
- Evaluation
- Key results
- Limitations

PAPER SUMMARIES:

{json.dumps(infos, ensure_ascii=False)}

Use only the supplied summaries.
Do not invent information.
"""

    return llm.generate_json(prompt)


# ---------------------------------------------------------
# RESEARCH GAP ANALYSIS
# ---------------------------------------------------------

def research_gaps(store: PaperStore, pids: list[str]) -> dict:
    """Identify research gaps across selected papers."""

    parts = []

    for pid in pids:
        chunks = store.retrieve_multi(
            pid,
            [
                "research limitations and weaknesses",
                "future work and open problems",
                "assumptions and unexplored areas"
            ],
            k=2
        )

        parts.append(
            f"PAPER: {store.label(pid)}\n"
            f"{_context(chunks, max_chars=2500)}"
        )

    infos = {
        store.label(pid): store.papers[pid].get("info") or {}
        for pid in pids
    }

    prompt = f"""
You are an academic research advisor.

Identify meaningful research gaps from the supplied papers.

Return ONLY valid JSON:

{{
    "gaps": [
        {{
            "gap": "Specific research gap",
            "evidence": "Evidence with page references where possible",
            "suggested_direction": "Suggested research direction",
            "difficulty": "Medium"
        }}
    ],
    "cross_paper_opportunities": [
        "Opportunity combining multiple papers"
    ]
}}

Instructions:

1. Identify 4-7 gaps only when the evidence supports them.
2. Difficulty must be Low, Medium or High.
3. Include page references such as [p.3] when available.
4. Do not invent evidence.
5. Avoid generic research suggestions.

STRUCTURED SUMMARIES:

{json.dumps(infos, ensure_ascii=False)}

RETRIEVED EXCERPTS:

{chr(10).join(parts)}
"""

    return llm.generate_json(prompt)


# ---------------------------------------------------------
# QUESTION ANSWERING
# ---------------------------------------------------------

def ask(store: PaperStore, pids: list[str], question: str) -> str:
    """Answer a question using retrieved paper content."""

    parts = []

    for pid in pids:
        chunks = store.retrieve(
            pid,
            question,
            k=2
        )

        parts.append(
            f"PAPER: {store.label(pid)}\n"
            f"{_context(chunks, max_chars=2500)}"
        )

    prompt = f"""
You are an academic research assistant.

Answer the user's question using ONLY the supplied excerpts.

QUESTION:

{question}

RESEARCH PAPER EXCERPTS:

{chr(10).join(parts)}

INSTRUCTIONS:

1. Give a clear and useful answer.
2. Mention which paper supports each important point.
3. Include page references such as [p.3].
4. Do not invent facts.
5. If the answer is not in the excerpts, say so.
"""

    return llm.generate(prompt)
