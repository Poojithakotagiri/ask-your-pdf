"""
Stage 1 Q&A: no retrieval yet — the whole extracted document (or as much of
it as fits) is stuffed into the prompt as context. This is intentionally
simple; Stage 2 swaps this for chunking + embeddings + retrieval (RAG) so
larger documents scale.

Uses Google's Gemini API, which has a free tier (no payment method needed
to get started) — get a key at https://aistudio.google.com/apikey
"""

import os
from google import genai

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Rough char cap to stay comfortably within context window for Stage 1.
# (~4 chars/token heuristic; adjust freely once you swap in RAG.)
MAX_CONTEXT_CHARS = 60_000

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions using ONLY the "
    "provided document text. If the answer isn't in the document, say so "
    "clearly instead of guessing. When useful, mention which page the "
    "answer came from (page numbers are marked like [Page N] in the text)."
)


def answer_question(document_text: str, question: str, filename: str, history: list | None = None) -> str:
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    context = document_text
    truncated = False
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS]
        truncated = True

    doc_message = (
        f"Document: {filename}\n\n"
        f"--- DOCUMENT TEXT START ---\n{context}\n--- DOCUMENT TEXT END ---"
    )
    if truncated:
        doc_message += (
            "\n\n(Note: the document was too long and was truncated for this "
            "request — mention this if it seems relevant to the answer.)"
        )

    # Document first, then earlier turns (so follow-ups like "what about the
    # next section?" work), then the new question.
    user_content = [
        {"role": "user", "parts": [{"text": doc_message}]},
        {"role": "model", "parts": [{"text": "Understood. I'll answer using only this document."}]},
    ]
    for turn in (history or []):
        role = "user" if turn.get("role") == "user" else "model"
        text = str(turn.get("text", ""))[:4000]
        if text:
            user_content.append({"role": role, "parts": [{"text": text}]})
    user_content.append({"role": "user", "parts": [{"text": question}]})

    response = client.models.generate_content(
        model=MODEL,
        contents=user_content,
        config={
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.2,
        },
    )
    return response.text