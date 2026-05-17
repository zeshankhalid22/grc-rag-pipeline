import asyncio
from functools import lru_cache

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from app.core.config import settings


def _build_prompt(query: str, context: str) -> str:
    return (
        "You are a compliance assistant. Use only the provided context to answer.\n"
        "If the context is insufficient, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )


@lru_cache()
def _load_model_stack():
    tokenizer = AutoTokenizer.from_pretrained(settings.LLM_MODEL)
    model_kind = "seq2seq"
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(settings.LLM_MODEL)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(settings.LLM_MODEL)
        model_kind = "causal"
    model.eval()
    return tokenizer, model, model_kind


def _generate_answer_sync(query: str, context: str) -> str:
    if not context.strip():
        return "I could not find relevant context in the indexed documents to answer this query."

    prompt = _build_prompt(query, context)
    tokenizer, model, model_kind = _load_model_stack()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=settings.LLM_MAX_NEW_TOKENS,
            do_sample=False,
        )

    text = tokenizer.decode(output_tokens[0], skip_special_tokens=True).strip()
    if model_kind == "causal" and text.startswith(prompt):
        text = text[len(prompt) :].strip()

    if not text:
        return "I could not generate a reliable answer from the retrieved context."
    return text


async def generate_answer(query: str, context: str) -> str:
    return await asyncio.to_thread(_generate_answer_sync, query, context)
