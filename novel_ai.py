"""Novel-only Instructor features (draft / outline / proofread / RAG ask).

This module knows NOTHING about general chat. Telegram /ai lives in
``ai_chat``. Both sit on the shared engine in ``endpoint_ai``:

    endpoint_ai  -> shared Instructor client, model, retries, token cap
    novel_ai     -> THIS file: chapter schemas + novel prompts only
    ai_chat      -> general /ai schema + prompt only

Schemas here implement the reference mechanics:
  1. Structured outputs: define a Pydantic schema, pass
     ``response_model=...``, get a native object back (``draft.prose``)
     instead of parsing delimiter-split strings.
  2. RAG context economics: callers retrieve only top-k passages
     (~4 chars/token) instead of dumping the whole book into the prompt.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from endpoint_ai import MODEL, create_structured  # shared engine, re-exported

__all__ = [
    "MODEL",
    "Scene",
    "ChapterOutline",
    "NovelDraft",
    "RagAnswer",
    "ReceiptExample",
    "extract_receipt",
    "outline_chapter",
    "draft_chapter",
    "proofread_chapter",
    "answer_from_rag",
]


# ---------------------------------------------------------------------------
# Novel schemas (the "define the schema" step from the reference)
# ---------------------------------------------------------------------------
class Scene(BaseModel):
    heading: str = Field(description="Short scene heading, e.g. 'INT. MARKET - DAY'")
    location: str = Field(description="Where the scene happens")
    characters: list[str] = Field(description="Characters present in this scene")
    summary: str = Field(description="2-3 sentence summary of what happens")
    dialogue: list[str] = Field(description="Key dialogue lines, each prefixed with the speaker name")


class ChapterOutline(BaseModel):
    title: str
    chapter_number: int
    premise: str = Field(description="One-paragraph premise for the chapter")
    scenes: list[Scene]
    estimated_words: int = Field(description="Target word count for the chapter")


def _word_count(text: str) -> int:
    return len((text or "").split())


class NovelDraft(BaseModel):
    """Structured chapter draft (TG_TAG contract).

    ``continuity_update`` replaces TG_TAG's old [[CONTINUITY_UPDATE_BEGIN]]
    delimiter parsing: Instructor guarantees the field exists, so callers
    never split raw text to find canon notes.
    """

    title: str = Field(description="The assigned chapter title, verbatim")
    chapter_number: int
    prose: str = Field(description="The full chapter prose only (no heading, no notes)")
    continuity_update: str = Field(
        description="Cumulative canon update: events, character knowledge/status, "
                    "locations, promises, unresolved threads, facts that must not change"
    )
    word_count: int = Field(description="Word count of prose only")
    cliffhanger: str = Field(description="One-sentence cliffhanger ending the chapter")
    characters_used: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_word_count(self):
        actual = _word_count(self.prose)
        # Trust the prose, not the model's arithmetic: correct the count and
        # reject only truly empty drafts (range enforcement is the caller's
        # retry loop, since only it knows min/max).
        self.word_count = actual
        if actual == 0:
            raise ValueError("prose must not be empty")
        return self


class RagAnswer(BaseModel):
    """Novel-manuscript Q&A answer (UI 'Ask the manuscript' / TG_TAG Ask AI)."""

    answer: str = Field(description="Answer grounded only in the retrieved passages")
    supporting_chunk_ids: list[str] = Field(description="Chunk ids actually used")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence the passages support the answer")


class ReceiptExample(BaseModel):
    """Schema from the reference notes, kept as a smoke-test endpoint model."""

    store_name: str
    total_amount: float
    items: list[str]


# ---------------------------------------------------------------------------
# Novel structured calls (all go through the shared endpoint_ai engine)
# ---------------------------------------------------------------------------
def extract_receipt(text: str, model: str | None = None) -> ReceiptExample:
    return create_structured(ReceiptExample, [
        {"role": "user", "content": f"Extract data from this text: {text}"},
    ], model=model)


def outline_chapter(premise: str, context_chunks: list[dict] | None = None,
                    model: str | None = None) -> ChapterOutline:
    context = ""
    if context_chunks:
        context = "\n\n".join(
            f"[{c.get('chunk_id')}] {c.get('text', '')}" for c in context_chunks
        )
    prompt = (
        "You are a novelist's planning assistant. Outline the next chapter.\n"
        f"Premise: {premise}\n"
    )
    if context:
        prompt += f"\nRelevant manuscript passages (RAG context):\n{context}\n"
    prompt += (
        "\nStay inside the supplied premise/canon; do not invent unrelated "
        "mysteries or rules. Return a structured chapter outline."
    )
    return create_structured(
        ChapterOutline, [{"role": "user", "content": prompt}],
        model=model, creative=True, novel=True,
    )


def draft_chapter(premise: str, outline: ChapterOutline | dict | None = None,
                  context_chunks: list[dict] | None = None,
                  model: str | None = None,
                  *,
                  chapter_number: int | None = None,
                  assigned_title: str | None = None,
                  system_prompt: str | None = None,
                  min_words: int | None = None,
                  max_words: int | None = None,
                  target_words: int | None = None,
                  correction: str | None = None) -> NovelDraft:
    """Draft one chapter as a structured NovelDraft.

    ``outline`` accepts either a ChapterOutline or a free-form beat dict
    (TG_TAG's saved chapter_plan: title/summary/goal/conflict/...), which is
    embedded verbatim in the prompt. Word-range retrying stays with the
    caller: pass ``correction`` describing the previous count miss.
    """
    parts = []
    if system_prompt:
        parts.append(system_prompt)
    parts.append(f"Premise: {premise}")
    if chapter_number is not None:
        parts.append(f"Write Chapter {chapter_number}.")
    if assigned_title:
        parts.append(
            f"Assigned chapter title (return verbatim in title, do not reuse "
            f"or alter another chapter's title): {assigned_title}"
        )
    if outline is not None:
        outline_text = outline.model_dump_json() if isinstance(outline, ChapterOutline) else str(outline)
        parts.append(f"Chapter beats to follow:\n{outline_text}")
    if context_chunks:
        parts.append("Relevant manuscript passages (RAG context):\n" +
                     "\n\n".join(f"[{c.get('chunk_id')}] {c.get('text', '')}" for c in context_chunks))
    if min_words and max_words:
        parts.append(
            f"The chapter prose itself must be between {min_words} and {max_words} words"
            + (f"; aim for approximately {target_words}." if target_words else ".")
            + " Count only the story, not the heading or continuity notes."
        )
    if correction:
        parts.append(f"WORD-COUNT CORRECTION REQUIRED\n{correction}")
    parts.append(
        "Write the chapter prose now and return the structured draft: prose only "
        "in `prose`, cumulative canon notes in `continuity_update`."
    )
    return create_structured(
        NovelDraft, [{"role": "user", "content": "\n\n".join(parts)}],
        model=model, creative=True, novel=True,
    )


def proofread_chapter(draft: NovelDraft, *, min_words: int | None = None,
                      max_words: int | None = None,
                      model: str | None = None) -> NovelDraft:
    """Structured proofread: same schema out, canon preserved."""
    parts = [
        "Proofread this complete novel chapter for grammar, spelling, punctuation, "
        "and clear, accessible English. Keep the same point of view, voice, events, "
        "names, facts, boundaries, and ending. Do not add or remove scenes or change "
        "continuity. Preserve distinctive character voices and vary sentence rhythm "
        "naturally. This is an editorial quality pass, not an attempt to disguise "
        "authorship or bypass any platform review.",
    ]
    if min_words and max_words:
        parts.append(
            f"The revised story prose must remain between {min_words} and {max_words} words; "
            "aim for approximately the same length. Count only prose."
        )
    parts.append(f"Chapter to proofread:\n{draft.model_dump_json()}")
    parts.append(
        "Return the complete revised chapter in the same structured schema, keeping "
        "`continuity_update` unchanged except to fix an obvious inconsistency."
    )
    return create_structured(
        NovelDraft, [{"role": "user", "content": "\n\n".join(parts)}],
        model=model, creative=True, novel=True,
    )


def answer_from_rag(question: str, hits: list[dict], model: str | None = None) -> RagAnswer:
    passages = "\n\n".join(
        f"[{h.get('chunk_id')}] {h.get('text', '')}" for h in hits
    ) or "(no passages retrieved)"
    return create_structured(RagAnswer, [
        {"role": "system", "content": "Answer only from the retrieved passages. Cite chunk ids you used. If the passages do not answer the question, say so and set confidence to 0."},
        {"role": "user", "content": f"Passages:\n{passages}\n\nQuestion: {question}"},
    ], model=model)
