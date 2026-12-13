"""Project settings and the LLM-track functions.

The data functions live in the other modules of this folder: first_look, data_quality,
explore_texts and prepare_documents.

The rule from the brief: Python logic goes in `.py` files, and the notebooks
hold the narrative. The app imports the same functions, so the text it receives
goes through exactly the same cleaning as your training data.

To use this module from a notebook in `notebooks/`:

    import sys
    sys.path.append("..")
    from src.functions import *

and from the app in `app/`, the same two lines with `sys.path.append(".")` when
you run `streamlit run app/streamlit_app.py` from the repo root.

To use the data modules as well, also add `src` itself to the path (they import
each other by bare name), and import each one: `from src.first_look import *`.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.eval_checks import (Answer, check_constraints, list_coverage, lookup, norm, score_run, source_hit,
                             summarize)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"

RANDOM_STATE = 42
LLM_MODEL = "gpt-6-luna"                                    # LLM track: one place to change the model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
USD_PER_1M_TOKENS = {"input": 0.10, "output": 0.50}         # gpt-6-luna, standard tier (Nov 2026): update with the model
BASELINE_RUN = ROOT / "data" / "processed" / "baseline_llm_alone.json"


# Baseline: the LLM alone, no retrieval and no tools

BASELINE_INSTRUCTIONS = """You are a film guide for the Criterion Collection. Answer from what you know.

Fill in these fields:
- answer: a short answer in plain text. Write any number the question asks for in digits.
- picks: the film titles you recommend or list, as the Criterion Collection titles them, with no year or
  other notes. Give three for a recommendation unless the question asks for another number. Give every
  film that qualifies for a "which films" question. Leave it empty for a question about one fact.
- refused: true only if you cannot answer. The answer must then start with "I don't know".

Recommend only films that are in the Criterion Collection. If the question cannot be answered reliably,
for example because it needs live, undocumented or future information, say so instead of guessing."""

BASELINE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answer", "picks", "refused"],
    "properties": {"answer": {"type": "string"}, "picks": {"type": "array", "items": {"type": "string"}},
                   "refused": {"type": "boolean"}},
}


def token_cost(input_tokens: int, output_tokens: int) -> float:
    """Cost in USD. Output tokens already include any reasoning tokens."""
    return (input_tokens * USD_PER_1M_TOKENS["input"] + output_tokens * USD_PER_1M_TOKENS["output"]) / 1_000_000


def ask_llm_alone(question: str, client: OpenAI) -> dict:
    """One question to the model, with no retrieval: its parsed answer plus tokens, cost and time."""
    start = time.time()
    response = client.responses.create(
        model=LLM_MODEL, instructions=BASELINE_INSTRUCTIONS, input=question,
        text={"format": {"type": "json_schema", "name": "film_answer", "strict": True, "schema": BASELINE_SCHEMA}},
    )
    usage = response.usage
    return {**json.loads(response.output_text), "model": response.model, "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens, "cost_usd": token_cost(usage.input_tokens, usage.output_tokens),
            "seconds": round(time.time() - start, 2)}


def run_baseline(eval_set: pd.DataFrame, path: Path = BASELINE_RUN, refresh: bool = False) -> tuple[dict, pd.DataFrame]:
    """({question id: Answer}, one row per question with tokens and cost). The run is saved to `path`
    and reused, so rerunning the notebook costs nothing; refresh=True calls the model again."""
    if path.exists() and not refresh:
        log = json.loads(path.read_text(encoding="utf-8"))
    else:
        load_dotenv(ROOT / ".env")
        client = OpenAI()
        log = [{"id": int(q["id"]), **ask_llm_alone(q["question"], client)} for _, q in eval_set.iterrows()]
        path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    answers = {row["id"]: Answer(text=row["answer"], picks=row["picks"], refused=row["refused"],
                                 cost_usd=row["cost_usd"]) for row in log}     # no retrieval, so no sources
    return answers, pd.DataFrame(log)


def pick_precision(question: pd.Series, answer: Answer, cat: pd.DataFrame) -> float | None:
    """Automatic part of precision@k for the pick questions: the share of the k picks that are in the
    catalogue and meet the hard constraints. A missing pick counts as wrong. None for other questions."""
    if question["auto_check"] not in ("constraints", "seed_excluded", "decades_differ"):
        return None
    params = json.loads(question["auto_params"])
    k = params.pop("k", 3)

    def valid(title: str) -> bool:
        if question["auto_check"] == "constraints":
            return check_constraints(Answer(picks=[title]), cat, k=1, **params)[0]
        if question["auto_check"] == "seed_excluded" and norm(title) == norm(params["seed"]):
            return False
        return lookup(cat, title) is not None

    return sum(valid(title) for title in answer.picks[:k]) / k


# LLM track: retrieval

CHROMA_DIR = MODELS / "chroma"
COLLECTION_NAME = "criterion_chunks"
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family", "Fantasy",
          "History", "Horror", "Music", "Mystery", "Romance", "Science Fiction", "TV Movie", "Thriller", "War", "Western"]
_METADATA_FIELDS = ("film_id", "title", "year", "decade", "director", "film_spine", "country", "genres", "runtime",
                    "section", "section_type", "spoilers", "source", "source_title", "revid", "url", "n_words")
RUNS_DIR = ROOT / "data" / "processed" / "pipeline_runs"
FETCH_FACTOR = 5                                            # candidates per final chunk when hybrid search reorders them
RRF_CONSTANT = 60                                           # standard damping value for reciprocal rank fusion
_QUERY_STOP_WORDS = ENGLISH_STOP_WORDS | {"film", "films", "movie", "movies", "collection", "criterion"}   # would outweigh a rare term
_embedder = None
_openai_client = None
_keyword_index = None


def _openai() -> OpenAI:
    """Shared client. The retries ride out rate limits."""
    global _openai_client
    if _openai_client is None:
        load_dotenv(ROOT / ".env")
        _openai_client = OpenAI(max_retries=8)
    return _openai_client


def _embed(texts: list[str]) -> list[list[float]]:
    """Normalized embeddings from the local model (loaded on first use, so importing stays fast)."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=len(texts) > 1000).tolist()


def _flag(kind: str, value: str) -> str:
    """Metadata key for one genre, country or director, for example 'genre_science_fiction'."""
    return f"{kind}_{norm(value).replace(' ', '_')}"


def _chunk_metadata(chunk: dict) -> dict:
    """What Chroma stores for a chunk. Chroma has no empty values, and it cannot search inside a
    joined string such as 'Drama|Thriller', so each genre, country and director gets its own flag."""
    meta = {field: chunk[field] for field in _METADATA_FIELDS if chunk.get(field) is not None}
    for kind, field, separator in (("genre", "genres", "|"), ("country", "country", ", "), ("director", "director", ", ")):
        for value in (chunk.get(field) or "").split(separator):
            if value:
                meta[_flag(kind, value)] = True
    return meta


def build_index(documents: list[dict], path: Path = CHROMA_DIR, rebuild: bool = False):
    """Embed the chunks and store them, with their metadata, in a Chroma collection.
    An index that already holds every chunk is reused unless rebuild=True."""
    import chromadb
    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_or_create_collection(COLLECTION_NAME)
    if collection.count() == len(documents) and not rebuild:
        return collection
    client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(COLLECTION_NAME)
    embeddings = _embed([d["embed_text"] for d in documents])
    for start in range(0, len(documents), 2000):          # Chroma limits the size of one insert
        batch = documents[start:start + 2000]
        collection.add(ids=[d["chunk_id"] for d in batch], embeddings=embeddings[start:start + 2000],
                       documents=[d["embed_text"] for d in batch], metadatas=[_chunk_metadata(d) for d in batch])
    return collection


def update_index(documents: list[dict], path: Path = CHROMA_DIR) -> dict:
    """Bring the index in line with `documents` without rebuilding it: embed only new or changed chunks,
    give changed metadata to unchanged chunks (keeping their embeddings) and delete chunks that are gone.
    Returns how many chunks were added or re-embedded, updated and deleted."""
    import chromadb
    collection = chromadb.PersistentClient(path=str(path)).get_or_create_collection(COLLECTION_NAME)
    stored = collection.get(include=["documents", "metadatas"])
    old = {i: (text, meta) for i, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"])}
    new_ids = {d["chunk_id"] for d in documents}
    embed = [d for d in documents if d["chunk_id"] not in old or old[d["chunk_id"]][0] != d["embed_text"]]
    relabel = [d for d in documents if d["chunk_id"] in old and old[d["chunk_id"]][0] == d["embed_text"]
               and old[d["chunk_id"]][1] != _chunk_metadata(d)]
    gone = sorted(old.keys() - new_ids)
    for start in range(0, len(gone), 2000):
        collection.delete(ids=gone[start:start + 2000])
    # A chunk that changes is deleted and added again: Chroma's upsert merges metadata, so a flag the chunk no
    # longer has (a country renamed, say) would otherwise stay on it.
    for start in range(0, len(embed), 2000):
        batch = embed[start:start + 2000]
        ids = [d["chunk_id"] for d in batch]
        vectors = _embed([d["embed_text"] for d in batch])
        collection.delete(ids=[i for i in ids if i in old])
        collection.add(ids=ids, embeddings=vectors, documents=[d["embed_text"] for d in batch],
                       metadatas=[_chunk_metadata(d) for d in batch])
    for start in range(0, len(relabel), 2000):
        batch = relabel[start:start + 2000]
        ids = [d["chunk_id"] for d in batch]
        kept = collection.get(ids=ids, include=["embeddings"])
        vectors = dict(zip(kept["ids"], kept["embeddings"]))
        collection.delete(ids=ids)
        collection.add(ids=ids, embeddings=[vectors[i] for i in ids], documents=[d["embed_text"] for d in batch],
                       metadatas=[_chunk_metadata(d) for d in batch])
    return {"embedded": len(embed), "relabelled": len(relabel), "deleted": len(gone), "total": collection.count()}


def _where(filters: dict | None, extra: list[dict] | None = None) -> dict | None:
    """Chroma filter for years, runtime, genre, country and director, plus any `extra` clauses. Empty values are ignored."""
    filters = filters or {}
    clauses = list(extra or [])
    for key, field, operator in (("year_min", "year", "$gte"), ("year_max", "year", "$lte"),
                                 ("runtime_min", "runtime", "$gte"), ("runtime_max", "runtime", "$lte")):
        if filters.get(key) is not None:
            clauses.append({field: {operator: filters[key]}})
    clauses += [{_flag(kind, filters[kind]): True} for kind in ("genre", "country", "director") if filters.get(kind)]
    return None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _keyword_search(question: str, collection, n: int, where: dict | None) -> list[dict]:
    """The n best BM25 matches that meet the filter. The index is built on first use and kept in memory."""
    global _keyword_index
    if _keyword_index is None:
        from rank_bm25 import BM25Okapi
        rows = collection.get(include=["documents"])
        _keyword_index = (BM25Okapi([norm(document).split() for document in rows["documents"]]), rows["ids"])
    bm25, ids = _keyword_index
    allowed = set(collection.get(where=where, include=[])["ids"]) if where else None
    scores = bm25.get_scores([term for term in norm(question).split() if term not in _QUERY_STOP_WORDS])
    best = [ids[i] for i in np.argsort(-scores) if scores[i] > 0 and (allowed is None or ids[i] in allowed)][:n]
    if not best:
        return []
    rows = collection.get(ids=best, include=["documents", "metadatas"])
    found = {i: {"id": i, "text": text, "metadata": meta, "distance": None}
             for i, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"])}
    return [found[i] for i in best]


def _fuse_rankings(*rankings: list[dict]) -> list[dict]:
    """Merge ranked chunk lists by reciprocal rank fusion: a chunk near the top of either list rises."""
    scores: Counter = Counter()
    chunks: dict = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking):
            scores[chunk["id"]] += 1 / (RRF_CONSTANT + rank)
            chunks.setdefault(chunk["id"], chunk)
    return [chunks[i] for i, _ in scores.most_common()]


def retrieve(question: str, collection, k: int = 5, filters: dict | None = None, hybrid: bool = False,
             exclude: set[str] | None = None) -> list[dict]:
    """The k best chunks that meet the filters: id, text (with its header), metadata and distance.
    `hybrid` merges keyword search (BM25) with the embeddings. `exclude` holds normalized film titles
    whose chunks are dropped, so films already suggested in a conversation cannot come back."""
    where = _where(filters)
    n_results = k * FETCH_FACTOR if hybrid else k
    result = collection.query(query_embeddings=_embed([question]), n_results=n_results, where=where)
    ranked = [{"id": i, "text": text, "metadata": meta, "distance": distance} for i, text, meta, distance
              in zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])]
    if hybrid:
        ranked = _fuse_rankings(ranked, _keyword_search(question, collection, n_results, where))
    if exclude:
        ranked = [chunk for chunk in ranked if norm(chunk["metadata"].get("title", "")) not in exclude]
    return ranked[:k]


def catalog_lookup(filters: dict, collection) -> dict | None:
    """Read-only catalog tool: answer a list or count question from the catalog rows instead of from retrieved text.
    Returns a reply with the same fields as generate_answer, or None when the question should go to retrieval."""
    start = time.time()
    if filters.get("task") not in ("list", "count"):
        return None
    filters, facts = dict(filters), {"section_type": "catalog_facts"}
    spine_row = None
    if filters.get("director_of_spine") is not None:
        found = collection.get(where=_where(None, [facts, {"film_spine": filters["director_of_spine"]}]),
                               include=["documents", "metadatas"])
        if not found["ids"]:
            return None
        spine_row = {"id": found["ids"][0], "text": found["documents"][0], "metadata": found["metadatas"][0], "distance": None}
        filters["director"] = spine_row["metadata"]["director"].split(", ")[0]
    if _where(filters) is None:                             # nothing structured to look up
        return None
    rows = collection.get(where=_where(filters, [facts]), include=["documents", "metadatas"])
    matches = sorted(({"id": i, "text": text, "metadata": meta, "distance": None}
                      for i, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"])),
                     key=lambda chunk: (chunk["metadata"].get("year", 0), chunk["metadata"]["title"]))
    titles = [chunk["metadata"]["title"] for chunk in matches]
    if not matches:
        answer, picks = "I don't know: no film in the Collection meets those conditions.", []
    elif filters["task"] == "count":
        answer, picks = f"The Collection has {len(matches)} films that meet those conditions.", []
    else:
        answer, picks = f"{len(matches)} films in the Collection qualify: {'; '.join(titles)}.", titles
    retrieved = [spine_row, *matches] if spine_row else matches
    return {"answer": answer, "picks": picks, "refused": not matches, "cited_ids": [chunk["id"] for chunk in retrieved],
            "titles_removed": [], "input_tokens": 0, "output_tokens": 0, "seconds": round(time.time() - start, 2),
            "retrieved": retrieved, "route": "catalog"}


# LLM track: generation

FILTER_INSTRUCTIONS = """Extract the hard constraints from a question about films in the Criterion Collection.
Use null for anything the question does not state explicitly.
- year_min, year_max: the release years. "the 1970s" is 1970 to 1979.
- genre: only when the question asks for a kind of film, as in "a comedy". A theme is not a genre: "films that deal with war" has no genre.
- country: the country that produced the film, in English, as a full name such as "Japan" or "United States of America".
  For a country that no longer exists, use the name it had then: "Soviet Union" (Russian or Soviet films before 1992),
  "Czechoslovakia" (Czech or Slovak films before 1993), "Yugoslavia". Hong Kong is its own country, apart from China.
- director: the director's full name, only when the question names the person.
- runtime_min, runtime_max: the film's length in minutes, only when the question states a limit. "under 100 minutes" is a runtime_max of 99.
- director_of_spine: the spine number, only when the question identifies the director through a film's spine number.
- task: "count" if the question asks how many films meet some conditions. "list" if it asks for every film that meets some conditions and
  the fields above express all of those conditions. Otherwise "answer": a theme, mood, plot or anything else these fields cannot express makes it "answer"."""

_nullable = lambda kind: {"type": [kind, "null"]}
FILTER_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["year_min", "year_max", "genre", "country", "director", "runtime_min", "runtime_max", "director_of_spine", "task"],
    "properties": {"year_min": _nullable("integer"), "year_max": _nullable("integer"),
                   "genre": {"type": ["string", "null"], "enum": [*GENRES, None]},
                   "country": _nullable("string"), "director": _nullable("string"),
                   "runtime_min": _nullable("integer"), "runtime_max": _nullable("integer"),
                   "director_of_spine": _nullable("integer"), "task": {"type": "string", "enum": ["answer", "list", "count"]}},
}
_EXTENDED_FILTERS = ("runtime_min", "runtime_max", "director_of_spine", "task")

ANSWER_INSTRUCTIONS = """You are a film guide for the Criterion Collection. Answer only from the numbered sources in the message.
Do not use anything else you know, even if you are sure of it.

Fill in these fields:
- answer: a short answer in plain text. Write any number the question asks for in digits. Never reveal how a film ends.
- picks: the film titles you recommend, list or identify, exactly as the sources title them, with no year. Give three for a
  recommendation unless the question asks for another number. Give every film in the sources that qualifies for a "which films"
  question. Give the one film for a question that describes a film. Leave it empty for a question about a single fact.
- sources: the ids of the sources that support the answer, such as "S2".
- refused: true if the sources do not answer the question. The answer must then start with "I don't know"."""

FIRM_PICKS_RULE = """

For a recommendation, give the full number of picks whenever the sources hold enough films that fit, even if the fit is not perfect."""

THREE_PICKS_RULE = """

Give exactly three picks for any question that asks for films: a recommendation, "some films", "a few films", "what else
should I watch" or "which films". Give another number only when the question asks for a specific number or for every film.
Name each of the three picks in the answer.
Soft qualities such as a mood ("gentle", "uplifting"), a theme or a style are preferences, not conditions. When fewer than
three films in the sources fit every part of the question, fill the three picks with the closest fits from the sources that
still meet its hard conditions (years, country, genre, director, runtime). Put the best fit first, and let each looser pick's
reason say honestly how it fits. Give fewer than three only when the sources hold fewer than three films that meet the hard
conditions."""

ANSWER_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answer", "picks", "sources", "refused"],
    "properties": {"answer": {"type": "string"}, "picks": {"type": "array", "items": {"type": "string"}},
                   "sources": {"type": "array", "items": {"type": "string"}}, "refused": {"type": "boolean"}},
}

REASONS_RULE = """

- reasons: for each pick, in the same order, one short sentence, from the sources, on why it is a good pick for this
  question: what in the film matches what the question asks for. Do not repeat the title or reveal the ending.
  Give an empty string for a pick that answers a question about a single fact."""

REASONS_SCHEMA = {**ANSWER_SCHEMA, "required": [*ANSWER_SCHEMA["required"], "reasons"],
                  "properties": {**ANSWER_SCHEMA["properties"], "reasons": {"type": "array", "items": {"type": "string"}}}}


def _ask_json(client: OpenAI, instructions: str, message: str, name: str, schema: dict) -> tuple[dict, int, int]:
    """(parsed JSON reply, input tokens, output tokens)."""
    response = client.responses.create(
        model=LLM_MODEL, instructions=instructions, input=message,
        text={"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
    )
    return json.loads(response.output_text), response.usage.input_tokens, response.usage.output_tokens


def extract_filters(question: str, client: OpenAI | None = None) -> tuple[dict, int, int]:
    """(the question's hard constraints, input tokens, output tokens)."""
    filters, input_tokens, output_tokens = _ask_json(client or _openai(), FILTER_INSTRUCTIONS, question, "filters", FILTER_SCHEMA)
    return {key: value for key, value in filters.items() if value is not None}, input_tokens, output_tokens


def catalog_titles(collection) -> set[str]:
    """The normalized title of every film in the Collection, from the index's catalog-facts chunks."""
    rows = collection.get(where={"section_type": "catalog_facts"}, include=["metadatas"])
    return {norm(metadata["title"]) for metadata in rows["metadatas"]}


def generate_answer(question: str, retrieved: list[dict], client: OpenAI | None = None, catalog: set[str] | None = None,
                    runtime_header: bool = False, firm_picks: bool = False, three_picks: bool = True,
                    avoid: list[str] | None = None, reasons: bool = True) -> dict:
    """The grounded answer to a question from its retrieved chunks, with the cited ids, tokens and time.
    With `reasons`, the reply also gives one sentence per pick on why it fits the question (REASONS_RULE).
    With `catalog`, a named film outside the Collection triggers one retry, and any that remains is removed.
    `runtime_header` shows each source's runtime to the model, `firm_picks` adds FIRM_PICKS_RULE to the prompt
    and `three_picks` adds THREE_PICKS_RULE. Films in `avoid` (already suggested) are named as off limits and
    removed from the picks if the model gives them anyway."""
    start = time.time()
    if not retrieved:
        return {"answer": "I don't know: no film in the Collection meets those conditions.", "picks": [], "reasons": [],
                "refused": True, "cited_ids": [], "titles_removed": [], "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
    client = client or _openai()
    labels = {f"S{n}": chunk for n, chunk in enumerate(retrieved, 1)}
    def header(label: str, chunk: dict) -> str:
        runtime = chunk["metadata"].get("runtime") if runtime_header else None
        return f"[{label}] Runtime: {runtime} minutes" if runtime else f"[{label}]"

    context = "\n\n".join(f"{header(label, chunk)}\n{chunk['text']}" for label, chunk in labels.items())
    instructions = (ANSWER_INSTRUCTIONS + (REASONS_RULE if reasons else "") + (FIRM_PICKS_RULE if firm_picks else "")
                    + (THREE_PICKS_RULE if three_picks else ""))
    schema = REASONS_SCHEMA if reasons else ANSWER_SCHEMA
    off_limits = f"\n\nAlready suggested, so do not pick or name these films: {'; '.join(avoid)}." if avoid else ""
    message = f"Question: {question}{off_limits}\n\nSources:\n\n{context}"
    reply, input_tokens, output_tokens = _ask_json(client, instructions, message, "film_answer", schema)
    reply["picks_given"] = list(reply["picks"])                 # the reasons follow this order, before any pick is removed
    removed: list[str] = []
    if catalog:
        outside = [p for p in reply["picks"] if norm(p) not in catalog]
        if outside:
            reminder = f"\n\nThese films are not in the Collection, so do not name them anywhere: {', '.join(outside)}."
            reply, more_input, more_output = _ask_json(client, instructions, message + reminder, "film_answer", schema)
            reply["picks_given"] = list(reply["picks"])
            input_tokens, output_tokens = input_tokens + more_input, output_tokens + more_output
            removed = list(dict.fromkeys([*outside, *(p for p in reply["picks"] if norm(p) not in catalog)]))
            reply["picks"] = [p for p in reply["picks"] if norm(p) in catalog]
            if any(norm(title) in norm(reply["answer"]) for title in removed):      # still named in the prose
                reply["answer"] = (f"From the Collection: {', '.join(reply['picks'])}." if reply["picks"]
                                   else "I don't know: the sources name no film in the Collection that fits.")
                reply["refused"] = not reply["picks"]
    if avoid:
        repeated = {norm(title) for title in avoid}
        reply["picks"] = [p for p in reply["picks"] if norm(p) not in repeated]
    reason_of = {norm(pick): reason.strip() for pick, reason in zip(reply["picks_given"], reply.get("reasons", []))}
    return {"answer": reply["answer"], "picks": reply["picks"], "reasons": [reason_of.get(norm(p), "") for p in reply["picks"]],
            "refused": reply["refused"],
            "cited_ids": [labels[s]["id"] for s in reply["sources"] if s in labels], "titles_removed": removed,
            "input_tokens": input_tokens, "output_tokens": output_tokens, "seconds": round(time.time() - start, 2)}


def answer_question(question: str, collection, k: int = 5, client: OpenAI | None = None, catalog: set[str] | None = None,
                    hybrid: bool = False, runtime_header: bool = False, firm_picks: bool = False, tool: bool = False,
                    three_picks: bool = True, avoid: list[str] | None = None, reasons: bool = True) -> dict:
    """Retrieve, prompt and answer; return the answer, the cited ids, the retrieved ids and the tokens.
    With `tool`, list and count questions on catalog fields are answered by catalog_lookup instead.
    `three_picks` makes three picks the default, films in `avoid` are kept out of the sources and the picks,
    and `reasons` adds one sentence per pick on why it fits."""
    client = client or _openai()
    start = time.time()
    filters, input_tokens, output_tokens = extract_filters(question, client)
    reply = catalog_lookup(filters, collection) if tool else None
    exclude = {norm(title) for title in avoid} if avoid else None
    retrieved = reply["retrieved"] if reply else retrieve(question, collection, k, filters, hybrid, exclude)
    reply = reply or generate_answer(question, retrieved, client, catalog, runtime_header, firm_picks, three_picks, avoid,
                                     reasons)
    input_tokens, output_tokens = input_tokens + reply["input_tokens"], output_tokens + reply["output_tokens"]
    return {**reply, "question": question, "filters": filters, "retrieved_ids": [chunk["id"] for chunk in retrieved],
            "retrieved": retrieved, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": token_cost(input_tokens, output_tokens), "seconds": round(time.time() - start, 2)}


# LLM track: comparing versions on the evaluation set

QUESTION_TYPES = {"recommendation": "Recommendations (1–6)", "similarity": "Recommendations (1–6)", "programming": "Recommendations (1–6)",
                  "catalog set": "Catalog sets and facts (7–11)", "catalog fact": "Catalog sets and facts (7–11)",
                  "film detail": "Film details (12–13)", "aggregation": "Counts and two-step lists (14–15)",
                  "multi-hop": "Counts and two-step lists (14–15)", "mood recommendation": "Mood recommendations (16–20)",
                  "plot identification": "Plot identification (21–23)", "plot keyword list": "Plot keyword lists (24–25)"}
UNANSWERABLE_TYPE = "Data cannot answer (26–30)"
CHART_COLORS = {"baseline": "#eb6834", "final": "#2a78d6", "surface": "#fcfcfb", "ink": "#0b0b0b", "ink_secondary": "#52514e",
                "grid": "#e1e0d9", "axis": "#c3c2b7"}

def freeze_filters(eval_set: pd.DataFrame, path: Path = RUNS_DIR / "filters.json") -> dict:
    """{question id: filters and tokens}, extracted once, so that every version retrieves under the same filters."""
    if path.exists():
        return {int(key): value for key, value in json.loads(path.read_text(encoding="utf-8")).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(extract_filters, eval_set["question"]))
    frozen = {int(i): {"filters": f, "input_tokens": a, "output_tokens": b} for i, (f, a, b) in zip(eval_set["id"], replies)}
    path.write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")
    return frozen


def extend_filters(frozen: dict, eval_set: pd.DataFrame, path: Path = RUNS_DIR / "filters_extended.json") -> dict:
    """Add the runtime limits, the spine lookup and the task to frozen filters. The filters already frozen
    are kept, so that the later versions differ from the earlier ones only in what they add."""
    if path.exists():
        return {int(key): value for key, value in json.loads(path.read_text(encoding="utf-8")).items()}
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(extract_filters, eval_set["question"]))
    extended = {int(i): {"filters": {**frozen[int(i)]["filters"], **{key: f[key] for key in _EXTENDED_FILTERS if key in f}},
                         "input_tokens": a, "output_tokens": b} for i, (f, a, b) in zip(eval_set["id"], replies)}
    path.write_text(json.dumps(extended, ensure_ascii=False, indent=1), encoding="utf-8")
    return extended


def run_version(name: str, eval_set: pd.DataFrame, collection, k: int, frozen: dict, refresh: bool = False,
                catalog: set[str] | None = None, hybrid: bool = False, runtime_header: bool = False,
                firm_picks: bool = False, tool: bool = False) -> list[dict]:
    """Answer the whole evaluation set with one version. The run is saved under RUNS_DIR and reused,
    so rerunning the notebook costs nothing; refresh=True calls the models again.
    With `catalog` (see catalog_titles), films outside the Collection are kept out of the answers.
    The other options are those of retrieve, generate_answer and answer_question."""
    path = RUNS_DIR / f"{name}.json"
    if path.exists() and not refresh:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if set(eval_set["id"]) <= {r["id"] for r in saved}:     # a run of fewer questions cannot stand in for this one
            return saved
    prepared = []
    for _, q in eval_set.iterrows():                       # retrieval stays sequential: the local model is not thread-safe
        start, filters = time.time(), frozen[int(q["id"])]["filters"]
        lookup = catalog_lookup(filters, collection) if tool else None
        retrieved = lookup["retrieved"] if lookup else retrieve(q["question"], collection, k, filters, hybrid)
        prepared.append((int(q["id"]), q["question"], retrieved, lookup, time.time() - start))
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(lambda p: p[3] or generate_answer(p[1], p[2], catalog=catalog, runtime_header=runtime_header,
                                                                  firm_picks=firm_picks), prepared))
    results = []
    for (qid, question, retrieved, _, retrieve_seconds), reply in zip(prepared, replies):
        input_tokens = reply["input_tokens"] + frozen[qid]["input_tokens"]
        output_tokens = reply["output_tokens"] + frozen[qid]["output_tokens"]
        results.append({**reply, "id": qid, "question": question, "k": k, "embedding_model": EMBEDDING_MODEL,
                        "filters": frozen[qid]["filters"], "retrieved": [{"id": c["id"], "metadata": c["metadata"]} for c in retrieved],
                        "input_tokens": input_tokens, "output_tokens": output_tokens,
                        "cost_usd": token_cost(input_tokens, output_tokens),
                        "seconds": round(reply["seconds"] + retrieve_seconds, 2)})
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def _source_labels(metadata: dict) -> list[str]:
    """Labels of a chunk in the form the evaluation set uses, at the level of the film or director."""
    return [f"{kind}:{metadata['title']}" for kind in "ATL"] + [f"L:{d}" for d in (metadata.get("director") or "").split(", ") if d]


def evaluate(results: list[dict], eval_set: pd.DataFrame, cat: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row per question: the automatic checks, retrieval hit, list coverage, precision, cost and time."""
    by_id, rows, answers = {r["id"]: r for r in results}, {}, {}
    for _, q in eval_set.iterrows():
        r = by_id[q["id"]]
        metadata = {chunk["id"]: chunk["metadata"] for chunk in r["retrieved"]}
        answers[q["id"]] = Answer(text=r["answer"], picks=r["picks"], refused=r["refused"], cost_usd=r["cost_usd"],
                                  sources=[label for chunk_id in r["cited_ids"] for label in _source_labels(metadata[chunk_id])])
        labels = [label for m in metadata.values() for label in _source_labels(m)]
        rows[q["id"]] = {"retrieval_hit": source_hit(Answer(sources=labels), q["expected_sources"]) if q["answerable"] == 1 else None,
                         "list_coverage": list_coverage(q, [m["title"] for m in metadata.values()], cat),
                         "pick_precision": pick_precision(q, answers[q["id"]], cat),
                         "titles_named": len(r["picks"]), "titles_outside": sum(lookup(cat, p) is None for p in r["picks"]),
                         "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"], "seconds": r["seconds"]}
    return score_run(eval_set, answers, cat, name).merge(pd.DataFrame.from_dict(rows, orient="index"), left_on="id", right_index=True)


def load_pipeline(config_path: Path = MODELS / "config.json") -> tuple:
    """(index, catalog titles, settings for answer_question), from what notebook 02 saved. The app starts here."""
    import chromadb
    config = json.loads(config_path.read_text(encoding="utf-8"))
    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
    return collection, catalog_titles(collection), {key: config[key] for key in ("k", "runtime_header", "firm_picks", "hybrid", "tool")}


def baseline_as_run(log: pd.DataFrame) -> list[dict]:
    """The baseline's log in the shape `evaluate` expects. It has no retrieval, so nothing is retrieved or cited."""
    return [{**row, "cited_ids": [], "retrieved": []} for row in log.to_dict("records")]


def results_by_type(scored: dict, eval_set: pd.DataFrame) -> pd.DataFrame:
    """Questions passed per question type, one column for each version in `scored`, plus the number of questions."""
    types = eval_set.set_index("id")["group"].map(lambda group: QUESTION_TYPES.get(group, UNANSWERABLE_TYPE))
    table = pd.DataFrame({"questions": types.value_counts()})
    for name, df in scored.items():
        table[name] = df.set_index("id")["auto_pass"].astype(bool).groupby(types).sum()
    return table.loc[[*dict.fromkeys(QUESTION_TYPES.values()), UNANSWERABLE_TYPE]]


def _failure_kind(row: pd.Series, result: dict, cat: pd.DataFrame, collection) -> str:
    """'tool', 'retrieval' (the evidence never reached the model) or 'generation' (it did, and the answer still failed)."""
    if result.get("route") == "catalog":
        return "tool"
    if not result["retrieved"] or (pd.notna(row["retrieval_hit"]) and not row["retrieval_hit"]):
        return "retrieval"
    if row["auto_check"] == "contains_groups":
        read = norm(" ".join(collection.get(ids=[c["id"] for c in result["retrieved"]], include=["documents"])["documents"]))
        answer = norm(row["answer"])
        missing = [g for g in json.loads(row["auto_params"])["groups"] if not any(norm(term) in answer for term in g)]
        return "generation" if all(any(norm(term) in read for term in g) for g in missing) else "retrieval"
    if row["auto_check"] == "set_from_catalog" and row["list_coverage"] <= list_coverage(row, result["picks"], cat):
        return "retrieval"
    return "generation"


def classify_failures(scored: pd.DataFrame, results: list[dict], eval_set: pd.DataFrame, cat: pd.DataFrame, collection) -> pd.DataFrame:
    """One row per failed automatic check, with the kind of failure."""
    by_id = {r["id"]: r for r in results}
    merged = scored.merge(eval_set[["id", "question", "auto_check", "auto_params"]], on="id")
    failed = merged[~merged["auto_pass"].astype(bool)]
    kinds = [_failure_kind(row, by_id[row["id"]], cat, collection) for _, row in failed.iterrows()]
    return failed.assign(failure=kinds)[["id", "question", "answer", "picks", "auto_detail", "failure"]]


def _style_chart(ax, title: str) -> None:
    """Recessive grid and axes, so the marks carry the chart."""
    ax.set_facecolor(CHART_COLORS["surface"])
    ax.figure.set_facecolor(CHART_COLORS["surface"])
    ax.set_title(title, loc="left", color=CHART_COLORS["ink"], fontsize=12, pad=26)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(CHART_COLORS["axis"])
    ax.tick_params(colors=CHART_COLORS["ink_secondary"], length=0)


def plot_two_versions(labels: list[str], baseline: list[float], final: list[float], title: str, xlabel: str) -> None:
    """Paired horizontal bars of two versions on one share scale, with the final version labeled."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(labels) + 1.5))
    positions = np.arange(len(labels))[::-1]
    ax.barh(positions + 0.19, baseline, height=0.32, color=CHART_COLORS["baseline"], label="LLM alone (baseline)")
    bars = ax.barh(positions - 0.19, final, height=0.32, color=CHART_COLORS["final"], label="Final version")
    ax.bar_label(bars, fmt="%.0f%%", padding=4, color=CHART_COLORS["ink_secondary"], fontsize=9)
    ax.set_yticks(positions, labels, color=CHART_COLORS["ink"])
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel(xlabel, color=CHART_COLORS["ink_secondary"])
    ax.grid(axis="x", color=CHART_COLORS["grid"], linewidth=0.8)
    ax.grid(axis="y", visible=False)
    _style_chart(ax, title)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, frameon=False, labelcolor=CHART_COLORS["ink_secondary"], fontsize=9, borderaxespad=0.1)
    fig.tight_layout()
    plt.show()


def plot_version_passes(labels: list[str], passes: list[int], baseline: int, total: int, title: str) -> None:
    """One bar per version in build order, with the baseline as a reference line."""
    import textwrap

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.bar([textwrap.fill(label, 10) for label in labels], passes, width=0.5, color=CHART_COLORS["final"])
    ax.bar_label(bars, labels=[str(passes[0]), *[""] * (len(passes) - 2), str(passes[-1])], padding=3, color=CHART_COLORS["ink_secondary"], fontsize=9)
    ax.axhline(baseline, color=CHART_COLORS["baseline"], linewidth=2)
    ax.annotate(f"LLM alone: {baseline}", (0, baseline), xytext=(-14, 5), textcoords="offset points", color=CHART_COLORS["ink_secondary"], fontsize=9)
    ax.set_ylim(0, total)
    ax.set_ylabel(f"Automatic checks passed, of {total}", color=CHART_COLORS["ink_secondary"])
    ax.grid(axis="y", color=CHART_COLORS["grid"], linewidth=0.8)
    ax.grid(axis="x", visible=False)
    _style_chart(ax, title)
    ax.tick_params(axis="x", colors=CHART_COLORS["ink"])
    fig.tight_layout()
    plt.show()


def tool_use(results: list[dict], eval_set: pd.DataFrame) -> pd.DataFrame:
    """Which route each question took against the route it should take: the catalog for lists and counts on catalog fields."""
    routes = {r["id"]: r.get("route", "retrieval") for r in results}
    expected = eval_set["auto_check"].isin(["set_from_catalog", "count_from_catalog"]).map({True: "catalog", False: "retrieval"})
    table = eval_set[["id", "question"]].assign(expected_route=expected, route=eval_set["id"].map(routes))
    return table.assign(correct=table["expected_route"] == table["route"])


def version_summary(scored: pd.DataFrame, eval_set: pd.DataFrame) -> pd.Series:
    """The headline numbers of one version, next to those of the baseline."""
    s = summarize(scored, eval_set)
    answerable = scored[scored["id"].isin(eval_set.loc[eval_set["answerable"] == 1, "id"])]
    return pd.Series({
        "retrieval_hit": answerable["retrieval_hit"].dropna().astype(bool).mean(),
        "list_coverage": scored["list_coverage"].dropna().mean(),
        "citation_hit": s["retrieval_hit_rate"],
        "auto_pass": s["auto_pass_rate"],
        "pick_precision": scored["pick_precision"].dropna().mean(),
        "titles_named": scored["titles_named"].sum(),
        "titles_outside": scored["titles_outside"].sum(),
        "false_refusal": s["false_refusal_rate"],
        "refused_unanswerable": s["refusal_rate_unanswerable"],
        "total_cost_usd": scored["cost_usd"].sum(),
        "mean_seconds": scored["seconds"].mean(),
        "input_tokens": scored["input_tokens"].sum(),
    })


# Deployment: the files the app needs that git ignores, kept in a private Hugging Face dataset

# Paths relative to the repo root, kept the same in the dataset. They hold TMDB data, which must not be
# republished, and licensed fonts, which must not be redistributed, so the dataset stays private and the
# deployed app reads it with a token from its secrets.
APP_FONTS = ["app/static/fonts/*.ttf", "app/static/fonts/*.otf"]
APP_FILES = ["models/chroma/**", "models/config.json", "data/processed/criterion_films.csv",
             "data/processed/criterion_films_enriched.csv", "data/processed/chunks_excluded.csv",
             "data/raw/wikipedia/articles_manifest.csv", *APP_FONTS]


def upload_app_files(repo_id: str, token: str) -> None:
    """Upload APP_FILES to a private dataset `repo_id` ("user/name"), creating it if needed. Run it once,
    and again whenever the index is rebuilt. It needs a token with write access."""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(ROOT), allow_patterns=APP_FILES,
                      ignore_patterns=["**/.DS_Store"], commit_message="Files for the Criterion Guide app")


def download_app_files(repo_id: str, token: str) -> None:
    """Download APP_FILES into the repo, at the paths the app reads. Done by the deployed app on its first
    start. A read-only token is enough."""
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(ROOT), allow_patterns=APP_FILES,
                      token=token)


# App: the film pages, the catalog and search

EXCLUDED_ARTICLES = ROOT / "data" / "processed" / "chunks_excluded.csv"


def wikipedia_page(title: str, section: str | None = None) -> str:
    """Link to the current version of a Wikipedia article, or of one of its sections."""
    from urllib.parse import quote
    url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
    return url + (f"#{quote(section.replace(' ', '_'))}" if section else "")


def latest_version(url: str) -> str:
    """A Wikipedia permalink to one revision (what the chunks store, so the evaluation can check the exact text)
    turned into a link to the current version of the same page and section. Other links are returned unchanged."""
    from urllib.parse import parse_qs, unquote, urlsplit
    parts = urlsplit(url)
    if parts.netloc != "en.wikipedia.org" or not parts.path.endswith("index.php"):
        return url
    title = parse_qs(parts.query).get("title", [""])[0]
    return wikipedia_page(title, unquote(parts.fragment).replace("_", " ") or None) if title else url


def film_key(title: str, year) -> str:
    """The id of one film in the app's links, from its title and year, for example 'seven-samurai-1954'."""
    year = "" if year is None or pd.isna(year) or year == "" else str(int(year))
    return f"{norm(title)} {year}".strip().replace(" ", "-")


# criterion.com pages for films Wikidata has no Criterion ID for, found on criterion.com (December 2026). They fill
# only a missing link. Films in an anthology of shorts have no page of their own, so they link to the set's page;
# a film's own sets are listed first, so the first one decides. Laserdisc-only titles have no page at all.
_CRITERION = "https://www.criterion.com/films/{}"
CRITERION_SET_LINKS = {
    "By Brakhage: An Anthology, Volume One": _CRITERION.format(731),
    "By Brakhage: An Anthology, Volume Two": _CRITERION.format(23953),
    "A Hollis Frampton Odyssey": _CRITERION.format(27945),
    "Science is Fiction: 23 Films by Jean Painlevé": _CRITERION.format(1286),
    "Sara Gómez’s Revolutionary Cuba": "https://www.criterion.com/boxsets/9119",
    "Les Blank: Always for Pleasure": _CRITERION.format(28658),
    "The Golden Age of Television": _CRITERION.format(3560),
    "W.C. Fields - Six Short Films": _CRITERION.format(618),
    "Scorsese Shorts": _CRITERION.format(30616),
    "The Kennedy Films of Robert Drew & Associates": _CRITERION.format(28907),
    "Return to Reason: Four Films by Man Ray": _CRITERION.format(34101),
}
CRITERION_FILM_LINKS = {key: _CRITERION.format(film_id) for key, film_id in {
    "che-part-one-2008": 20987, "che-part-two-2008": 20987,                    # one release, Che
    "cold-water-1994": 29385, "hero-1966": 28449, "martha-graham-dance-on-film-1959": 835,
    "human-condition-i-no-greater-love-1959": 2106, "human-condition-ii-road-to-eternity-1959": 2106,
    "human-condition-iii-a-soldier-s-prayer-1961": 2106,                      # one release, The Human Condition
    "ingmar-bergman-makes-a-movie-1963": 569,                                 # a supplement on Winter Light
    "age-of-the-medici-1973": 1025, "cartesius-1974": 1026,
    "great-chase-1962": 1079, "love-goddesses-1965": 1079,                    # released together as Three Documentaries
    "jimi-plays-monterey-1986": 722, "shake-otis-at-monterey-1986": 722,      # one disc
    "poto-and-cabengo-1980": 27948, "routine-pleasures-1986": 27947,
    "symbiopsychotaxiplasm-take-one-1968": 751, "symbiopsychotaxiplasm-take-212-2005": 751,
    "fanny-and-alexander-theatrical-version-1982": 201, "no-more-excuses-1968": 27940,
    "non-je-ne-regrette-rien-no-regret-1993": 31183,
}.items()}


# IMDb, Letterboxd and Metacritic pages for films the download leaves without: the TV series (those links are
# built from a TMDB movie record, which a series has none of), from Wikidata and checked on Letterboxd, and
# Metacritic pages found by title with the director confirmed. key -> (IMDb ID, Letterboxd slug, Metacritic path);
# None where there is no page. They fill only a missing link.
EXTERNAL_LINKS = {
    "berlin-alexanderplatz-1980": ("tt0080196", "berlin-alexanderplatz", None),
    "dekalog-1988": ("tt0092337", "dekalog", None),
    "scenes-from-a-marriage-1973": ("tt0070644", "scenes-from-a-marriage-1973-1", None),     # the series, not the film cut
    "eight-hours-don-t-make-a-day-1972": ("tt0068028", "eight-hours-dont-make-a-day", None),
    "world-on-a-wire-1973": ("tt0070904", "world-on-a-wire-1973", "movie/world-on-a-wire-1973"),
    "age-of-the-medici-1973": ("tt0069684", "the-age-of-the-medici", None),
    "cartesius-1974": ("tt0161382", "cartesius", None),
    "phantom-india-1969": ("tt0063914", "phantom-india", None),
    "tanner-88-1988": ("tt0094562", "tanner-88", None),
    "fishing-with-john-1992": ("tt0139776", "fishing-with-john", None),
    "personal-journey-with-martin-scorsese-through-american-movies-1995":
        ("tt0112120", "a-personal-journey-with-martin-scorsese-through-american-movies", None),
    "underground-railroad-2021": ("tt6704972", "the-underground-railroad-2021", "tv/the-underground-railroad"),
    "mangrove-2020": ("tt10551100", "mangrove-2020", "movie/small-axe-mangrove"),
    "lovers-rock-2020": ("tt10551102", "lovers-rock-2020", "movie/small-axe-lovers-rock"),
    "red-white-and-blue-2020": ("tt10551108", "red-white-and-blue-2020", "movie/small-axe-red-white-and-blue"),
    "alex-wheatle-2020": ("tt10551104", "alex-wheatle", "movie/small-axe-alex-wheatle"),
    "education-2020": ("tt10551106", "education-2020", "movie/small-axe-education"),
}
METACRITIC_LINKS = {    # key -> Metacritic path, for films (not series) found by title with the director confirmed
    "39-steps-1935": "movie/the-39-steps", "american-dream-1990": "movie/american-dream-1990",
    "angel-at-my-table-1990": "movie/an-angel-at-my-table", "asphalt-jungle-1950": "movie/the-asphalt-jungle",
    "babette-s-feast-1987": "movie/babettes-feast", "bamboozled-2000": "movie/bamboozled",
    "benny-s-video-1992": "movie/bennys-video-1992", "betty-blue-1986": "movie/betty-blue",
    "bitter-tears-of-petra-von-kant-1972": "movie/the-bitter-tears-of-petra-von-kant",
    "black-god-white-devil-1964": "movie/black-god-white-devil", "black-narcissus-1947": "movie/black-narcissus",
    "blackmail-1929": "movie/blackmail", "blast-of-silence-1961": "movie/blast-of-silence",
    "blood-of-a-poet-1930": "movie/the-blood-of-a-poet", "born-in-flames-1983": "movie/born-in-flames",
    "buck-and-the-preacher-1972": "movie/buck-and-the-preacher", "burden-of-dreams-1982": "movie/burden-of-dreams",
    "burmese-harp-1956": "movie/the-burmese-harp", "cairo-station-1958": "movie/cairo-station",
    "canterbury-tale-1944": "movie/a-canterbury-tale", "chan-is-missing-1982": "movie/chan-is-missing",
    "che-part-two-2008": "movie/che", "choose-me-1984": "movie/choose-me", "chop-shop-2007": "movie/chop-shop",
    "cold-water-1994": "movie/cold-water-1994", "comfort-of-strangers-1990": "movie/the-comfort-of-strangers",
    "compensation-1999": "movie/compensation", "cooley-high-1975": "movie/cooley-high",
    "coup-de-torchon-1981": "movie/coup-de-torchon", "cul-de-sac-1966": "movie/cul-de-sac",
    "damage-1992": "movie/damage", "darling-1965": "movie/darling-1965",
    "defending-your-life-1991": "movie/defending-your-life", "delta-1996": "movie/the-delta",
    "dick-johnson-is-dead-2020": "movie/dick-johnson-is-dead", "dogfight-1991": "movie/dogfight",
    "don-t-look-back-1967": "movie/bob-dylan-dont-look-back", "eating-raoul-1982": "movie/eating-raoul",
    "el-1953": "movie/el", "element-of-crime-1984": "movie/the-element-of-crime",
    "entertainer-1960": "movie/the-entertainer", "europa-1991": "movie/europa",
    "eyimofe-this-is-my-desire-2020": "movie/eyimofe-this-is-my-desire", "faces-1968": "movie/faces",
    "faya-dayi-2021": "movie/faya-dayi", "for-all-mankind-1989": "movie/for-all-mankind",
    "forbidden-games-1952": "movie/forbidden-games", "freaks-1932": "movie/freaks-1932",
    "gimme-shelter-1970": "movie/gimme-shelter-1970", "gray-s-anatomy-1997": "movie/grays-anatomy",
    "grey-gardens-1975": "movie/grey-gardens", "harold-and-maude-1971": "movie/harold-and-maude",
    "hearts-and-minds-1974": "movie/hearts-and-minds-re-release", "hit-1984": "movie/the-hit",
    "hollywood-shuffle-1987": "movie/hollywood-shuffle", "homicide-1991": "movie/homicide",
    "honeymoon-killers-1969": "movie/the-honeymoon-killers", "house-party-1990": "movie/house-party",
    "how-to-get-ahead-in-advertising-1989": "movie/how-to-get-ahead-in-advertising",
    "i-wanna-hold-your-hand-1978": "movie/i-wanna-hold-your-hand", "intervista-1987": "movie/intervista",
    "jean-de-florette-1986": "movie/jean-de-florette", "jubilee-1978": "movie/jubilee",
    "king-kong-vs-godzilla-1963": "movie/king-kong-vs-godzilla", "king-lear-1987": "movie/king-lear-1987",
    "knife-in-the-water-1962": "movie/knife-in-the-water", "koyaanisqatsi-1983": "movie/koyaanisqatsi",
    "kwaidan-1965": "movie/kwaidan", "la-cage-aux-folles-1978": "movie/la-cage-aux-folles",
    "la-ronde-1950": "movie/la-ronde", "last-hurrah-for-chivalry-1979": "movie/last-hurrah-for-chivalry",
    "le-grand-amour-1969": "movie/el-grand-amour-1969", "le-samourai-1967": "movie/le-samourai",
    "life-and-death-of-colonel-blimp-1943": "movie/the-life-and-death-of-colonel-blimp-1945",
    "lost-in-america-1985": "movie/lost-in-america", "love-affair-1939": "movie/love-affair-1939",
    "love-jones-1997": "movie/love-jones", "mahjong-1996": "movie/mahjong", "major-barbara-1941": "movie/major-barbara",
    "mala-noche-1985": "movie/mala-noche", "manon-of-the-spring-1986": "movie/manon-of-the-spring",
    "marty-1953": "movie/marty", "medium-cool-1969": "movie/medium-cool",
    "miracle-in-milan-1951": "movie/miracle-in-milan", "missing-1982": "movie/missing",
    "mississippi-masala-1991": "movie/mississippi-masala",
    "monsieur-hulot-s-holiday-1953": "movie/monsieur-hulots-holiday", "monterey-pop-1968": "movie/monterey-pop",
    "mother-and-the-whore-1973": "movie/the-mother-and-the-whore",
    "my-brilliant-career-1979": "movie/my-brilliant-career", "my-life-as-a-dog-1985": "movie/my-life-as-a-dog",
    "naked-kiss-1964": "movie/the-naked-kiss", "nostalghia-1983": "movie/nostalghia",
    "not-a-pretty-picture-1975": "movie/not-a-pretty-picture", "nowhere-1997": "movie/nowhere",
    "once-were-warriors-1994": "movie/once-were-warriors",
    "original-cast-album-company-1970": "movie/original-cast-album-company",
    "paris-is-burning-1990": "movie/paris-is-burning", "picnic-at-hanging-rock-1975": "movie/picnic-at-hanging-rock",
    "polyester-1981": "movie/polyester", "quai-des-orfevres-1947": "movie/quai-des-orfcvres-re-release",
    "rolling-thunder-revue-a-bob-dylan-story-by-martin-scorsese-2019": "movie/rolling-thunder-revue-a-bob-dylan-story-by-martin-scorsese",
    "round-midnight-1986": "movie/round-midnight", "rules-of-the-game-1939": "movie/the-rules-of-the-game",
    "secret-agent-1936": "movie/secret-agent", "shoeshine-1946": "movie/shoeshine",
    "shoot-the-piano-player-1960": "movie/shoot-the-piano-player", "shout-1978": "movie/the-shout",
    "sisters-1973": "movie/sisters-1973", "sling-blade-1996": "movie/sling-blade",
    "story-of-a-three-day-pass-1967": "movie/the-story-of-a-three-day-pass",
    "stranger-than-paradise-1984": "movie/stranger-than-paradise",
    "sweet-sweetback-s-baadasssss-song-1971": "movie/sweet-sweetbacks-baadasssss-song", "sweetie-1989": "movie/sweetie",
    "swept-away-1975": "movie/swept-away-1975", "take-out-2004": "movie/take-out",
    "tales-of-hoffmann-1951": "movie/the-tales-of-hoffmann", "tess-1979": "movie/tess",
    "testament-of-orpheus-1959": "movie/testament-of-orpheus",
    "thelonious-monk-straight-no-chaser-1988": "movie/thelonious-monk-straight-no-chaser",
    "they-live-by-night-1948": "movie/they-live-by-night",
    "thirty-two-short-films-about-glenn-gould-1993": "movie/thirty-two-short-films-about-glenn-gould",
    "this-is-not-a-burial-it-s-a-resurrection-2019": "movie/this-is-not-a-burial-its-a-resurrection",
    "through-a-glass-darkly-1961": "movie/through-a-glass-darkly", "time-2020": "movie/time-2020",
    "tiny-the-life-of-erin-blackwell-2016": "movie/tiny-the-life-of-erin-blackwell",
    "to-sleep-with-anger-1990": "movie/to-sleep-with-anger", "totally-fed-up-1993": "movie/totally-fed-up",
    "town-bloody-hall-1979": "movie/town-bloody-hall", "trafic-1971": "movie/trafic",
    "unbearable-lightness-of-being-1988": "movie/the-unbearable-lightness-of-being",
    "under-the-volcano-1984": "movie/under-the-volcano",
    "until-the-end-of-the-world-1991": "movie/until-the-end-of-the-world", "vanishing-1988": "movie/the-vanishing",
    "vanya-on-42nd-street-1994": "movie/vanya-on-42nd-street", "variety-lights-1950": "movie/variety-lights",
    "velvet-underground-2021": "movie/the-velvet-underground", "vengeance-is-mine-1979": "movie/vengeance-is-mine-1979",
    "victim-1961": "movie/victim", "victims-of-sin-1951": "movie/victims-of-sin-1951",
    "war-room-1993": "movie/the-war-room", "watermelon-man-1970": "movie/watermelon-man",
    "way-of-the-dragon-1972": "movie/the-way-of-the-dragon",
    "welcome-ii-the-terrordome-1995": "movie/welcome-ii-the-terrordome",
    "west-indies-the-fugitive-slaves-of-liberty-1979": "movie/west-indies-the-fugitive-slaves-of-liberty",
    "working-girls-1986": "movie/working-girls", "young-and-innocent-1937": "movie/young-and-innocent",
}


def _external_link(keys: pd.Series, position: int, url: str) -> pd.Series:
    """The links EXTERNAL_LINKS gives for these film keys, one of its three kinds."""
    return keys.map(lambda key: url.format(value) if (value := EXTERNAL_LINKS.get(key, (None,) * 3)[position]) else None)


# Each film's main country, for the country filters: the country the Wikipedia list gives it, else the first one
# TMDB lists. TMDB lists every co-producer (Brazil for Frances Ha), the list one country. The film page shows the
# others as co-producers, and the guide still searches all of them.
LIST_COUNTRY_NAMES = {"Angolia": "Angola", "Ivory Coast": "Côte d'Ivoire", "Republic of Macedonia": "North Macedonia",
                      "West Germany": "Germany"}    # the list's spellings -> TMDB's; TMDB has no West Germany
MAIN_COUNTRY_FIXES = {
    # the list gives the setting or the director's country, not the production
    "certified-copy-2010": "France", "el-norte-1983": "United States of America", "harder-they-come-1972": "Jamaica",
    "z-1969": "Algeria", "haxan-1922": "Sweden", "vampyr-1932": "Germany", "power-of-the-dog-2021": "New Zealand",
    "sweetie-1989": "Australia", "flesh-for-frankenstein-1973": "Italy", "taking-of-power-by-louis-xiv-1966": "France",
    "daytrippers-1996": "United States of America",
    # British productions the list marks American
    "lawrence-of-arabia-1962": "United Kingdom", "innocents-1961": "United Kingdom", "sabotage-1936": "United Kingdom",
    "spy-who-came-in-from-the-cold-1965": "United Kingdom", "night-and-the-city-1950": "United Kingdom",
    "man-who-fell-to-earth-1976": "United Kingdom", "corridors-of-blood-1959": "United Kingdom",
    "first-man-into-space-1959": "United Kingdom", "haunted-strangler-1958": "United Kingdom",
    # Soviet films the list gives today's country: the country names stay historical
    "brief-encounters-1967": "Soviet Union", "long-farewell-1971": "Soviet Union", "revenge-1989": "Soviet Union",
    "shadows-of-forgotten-ancestors-1965": "Soviet Union",
    # no list country, and TMDB's first country is a co-producer
    "2046-2004": "Hong Kong", "after-the-rehearsal-1984": "Sweden", "saraband-2003": "Sweden",
    "blaise-pascal-1972": "Italy", "il-bidone-1955": "Italy", "medea-1969": "Italy", "porcile-1969": "Italy",
    "my-crasy-life-1992": "United States of America", "routine-pleasures-1986": "United States of America",
}


def _list_countries() -> dict:
    """{film key: the country the Wikipedia list gives}, with the list's titles and years corrected as in load_tables.
    Empty if the list's table is missing (a server that has not downloaded it yet): the main country then falls
    back to MAIN_COUNTRY_FIXES and TMDB's first country, and the app still runs."""
    from first_look import COUNTRY_CORRECTIONS, FILM_CORRECTIONS, TITLE_CORRECTIONS
    path = ROOT / "data" / "processed" / "criterion_films.csv"
    if not path.exists():
        return {}
    listed = pd.read_csv(path)
    for (title, year), fixes in FILM_CORRECTIONS.items():
        if "year" in fixes:
            listed.loc[listed["title"].eq(title) & listed["year"].eq(year), "year"] = fixes["year"]
    listed["title"] = listed["title"].replace(TITLE_CORRECTIONS)
    listed = listed[listed["country"].notna()]
    names = listed["country"].map(lambda name: COUNTRY_CORRECTIONS.get(LIST_COUNTRY_NAMES.get(name, name),
                                                                     LIST_COUNTRY_NAMES.get(name, name)))
    return dict(zip((film_key(t, y) for t, y in zip(listed["title"], listed["year"])), names))


def load_catalog() -> pd.DataFrame:
    """One row per film for the app's pages, indexed by film_key: the same cleaned table the chunks were built
    from, so low-confidence TMDB matches have no overview or poster. Sorted by title, ignoring A, An and The."""
    import sys
    if str(ROOT / "src") not in sys.path:                     # the data modules import each other by bare name
        sys.path.append(str(ROOT / "src"))
    from first_look import load_tables
    from prepare_documents import prepare_films

    films, manifest = load_tables()
    df = prepare_films(films, manifest)
    excluded = set(pd.read_csv(EXCLUDED_ARTICLES)["article"]) if EXCLUDED_ARTICLES.exists() else set()
    has_article = df["article_status"].eq("ok") & ~df["wiki_title"].isin(excluded)
    df["wikipedia_url"] = [wikipedia_page(title) if ok else None for title, ok in zip(df["article_title"], has_article)]
    for column in ("genres", "countries"):
        df[column] = df[column].map(lambda value: list(value) if isinstance(value, (list, np.ndarray)) else [])
    df["decade"] = (df["year"] // 10 * 10).astype("Int64")
    listed = _list_countries()
    df["main_country"] = [MAIN_COUNTRY_FIXES.get(key) or listed.get(key) or (countries[0] if countries else None)
                          for key, countries in zip((film_key(t, y) for t, y in zip(df["title"], df["year"])), df["countries"])]
    df["key"] = [film_key(title, year) for title, year in zip(df["title"], df["year"])]
    df["imdb_url"] = df["imdb_url"].fillna(_external_link(df["key"], 0, "https://www.imdb.com/title/{}/"))
    df["letterboxd_url"] = df["letterboxd_url"].fillna(_external_link(df["key"], 1, "https://letterboxd.com/film/{}/"))
    metacritic = _external_link(df["key"], 2, "https://www.metacritic.com/{}").fillna(
        df["key"].map(METACRITIC_LINKS).map("https://www.metacritic.com/{}".format, na_action="ignore"))
    df["metacritic_url"] = df["metacritic_url"].fillna(metacritic)
    first_set = df["sets"].map(lambda value: value.split(" | ")[0] if isinstance(value, str) else None)
    df["criterion_url"] = (df["criterion_url"].fillna(df["key"].map(CRITERION_FILM_LINKS))
                           .fillna(first_set.map(CRITERION_SET_LINKS)))
    df["sort_title"] = df["title"].map(norm)
    df["search_text"] = [norm(" ".join(str(v) for v in values if isinstance(v, str)))
                         for values in zip(df["title"], df["tmdb_original_title"], df["director"])]
    return df.sort_values(["sort_title", "year"]).set_index("key", drop=False)


def search_films(catalog: pd.DataFrame, query: str) -> pd.DataFrame:
    """Films whose title, original title or director contains every word of the query (accents and case ignored)."""
    words = norm(query).split()
    if not words:
        return catalog.iloc[0:0]
    return catalog[catalog["search_text"].map(lambda text: all(word in text for word in words))]


FUZZY_CUTOFF = 0.75     # difflib's similarity (0 to 1) a misspelled word needs: "kurosowa" is 0.88 from "kurosawa",
                        # "seel" 0.75 from "seal"
FUZZY_SHORT_CUTOFF = 0.85   # for a 3-letter word: a letter missing or extra ("mod", "mood"), never a different
                            # letter, which makes another word ("kid", "kim"); shorter words must be spelled right


def fuzzy_search_films(catalog: pd.DataFrame, query: str) -> pd.DataFrame:
    """search_films for a query with typos: each query word may also be a word of the title, original title or
    director spelled a little differently. Closest spellings first. For when search_films finds nothing."""
    from difflib import SequenceMatcher, get_close_matches
    words = norm(query).split()
    if not words:
        return catalog.iloc[0:0]
    vocabulary = sorted({word for text in catalog["search_text"] for word in text.split()})
    cutoff = lambda word: FUZZY_CUTOFF if len(word) > 3 else FUZZY_SHORT_CUTOFF if len(word) == 3 else 1.0
    close = {word: {match: SequenceMatcher(None, word, match).ratio()
                    for match in get_close_matches(word, vocabulary, n=20, cutoff=cutoff(word))} for word in words}

    def score(text: str) -> float:      # how close the film's best spelling of each query word is, summed; 0 if one is missing
        own, total = set(text.split()), 0.0
        for word in words:
            best = 1.0 if word in text else max((ratio for match, ratio in close[word].items() if match in own), default=0)
            if not best:
                return 0.0
            total += best
        return total

    scores = catalog["search_text"].map(score)
    return catalog.assign(_score=scores)[scores > 0].sort_values("_score", ascending=False, kind="stable").drop(columns="_score")


def filter_catalog(catalog: pd.DataFrame, countries: list[str] = (), decades: list[int] = (),
                   genres: list[str] = ()) -> pd.DataFrame:
    """Films whose main country is one of the chosen countries, and that match any chosen decade and any chosen genre.
    An empty choice keeps everything."""
    keep = pd.Series(True, index=catalog.index)
    if countries:                              # each film's main country (see MAIN_COUNTRY_FIXES)
        keep &= catalog["main_country"].isin(countries)
    if decades:
        keep &= catalog["decade"].isin(decades)
    if genres:
        keep &= catalog["genres"].map(lambda values: bool(set(values) & set(genres)))
    return catalog[keep]


# The Editor's Picks page: a theme for some months, added over time. A film is picked when one of its TMDB keywords
# contains a `keywords` pattern as whole words, when it has one of the `genres`, or when its overview matches
# `overview`. `add` and `drop` list film keys by hand: films the data misses, and matches that are not on theme.
# `years` (first, last) keeps only the films of that period.
# Keywords in PICK_IGNORED never count: they contain a theme's word without being about it.
PICK_THEMES = {
    11: {"title": "Noirvember", "blurb": "Classic film noir, 1940 to 1959: crime, shadows and doomed heroes.",
         "keywords": r"film noir|neo-noir", "years": (1940, 1959),
         "add": ["rififi-1955", "bob-le-flambeur-1956", "drunken-angel-1948"],
         # tagged noir on TMDB, but thrillers, horror, melodrama or comedy instead
         "drop": ["casablanca-1942", "rebecca-1940", "cat-people-1942", "seventh-victim-1943",
                  "green-for-danger-1946", "monsieur-verdoux-1947", "chains-1949"],
         "intro": "French critics gave film noir its name in 1946, when a backlog of American thrillers reached "
                  "Paris after the war and looked darker than anything Hollywood had sent before. This selection "
                  "starts there, with Double Indemnity, The Killers and Detour, many of them made by émigrés like "
                  "Fritz Lang, Billy Wilder and Robert Siodmak, and follows the style as it spread. The blacklist "
                  "pushed Jules Dassin from The Naked City to London for Night and the City and to Paris for "
                  "Rififi, where Melville and Becker were shaping a French crime film of their own. Carol Reed "
                  "found noir in postwar Vienna and Belfast, Kurosawa in the black markets of occupied Tokyo. "
                  "By the late 1950s the mood had soured further, into the atomic paranoia of Kiss Me Deadly "
                  "and the cynicism of Sweet Smell of Success."},
    12: {"title": "Christmas at the Movies", "blurb": "Films set at Christmas, or around it.",
         "keywords": r"christmas|christmastime|santa claus", "overview": r"\bchristmas\b",
         "add": ["metropolitan-1990", "brazil-1985"],
         "intro": "Christmas in the Collection is rarely just cozy. There is the warmth of It's a Wonderful "
                  "Life and The Shop Around the Corner, and the great family feasts that open Fanny and Alexander "
                  "and gather the quarrelling clan of A Christmas Tale. Éric Rohmer sets a debate about faith and "
                  "chance on Christmas Eve in My Night at Maud's, and Metropolitan follows Manhattan debutantes "
                  "through their winter break. Elsewhere the season turns strange or cold: a hitman stalks New "
                  "York in Blast of Silence, a dystopia keeps up its decorations in Brazil, Dawn Davenport throws "
                  "a tantrum over cha-cha heels in Female Trouble, and Eyes Wide Shut wanders through a city lit "
                  "for the holidays. Many of these films use the season to show what is missing as much as what "
                  "is there."},
}
PICK_IGNORED = {"based on play or musical"}


def theme_films(catalog: pd.DataFrame, month: int) -> pd.DataFrame:
    """The films picked for one month's theme (see PICK_THEMES), in catalog order (by title)."""
    import re
    theme = PICK_THEMES[month]
    keywords = re.compile(rf"\b(?:{theme['keywords']})\b", re.IGNORECASE)
    keep = catalog["keywords"].map(lambda values: any(keywords.search(value) for value in values
                                                      if value.lower() not in PICK_IGNORED))
    if theme.get("genres"):
        keep |= catalog["genres"].map(lambda values: bool(set(values) & set(theme["genres"])))
    if theme.get("overview"):
        keep |= catalog["overview"].fillna("").str.contains(theme["overview"], case=False, regex=True)
    keep |= catalog.index.isin(theme.get("add", []))
    if theme.get("years"):                     # a theme limited to a period, hand-added films included
        keep &= catalog["year"].between(*theme["years"])
    keep &= ~catalog.index.isin(theme.get("drop", []))
    return catalog[keep]


# "More like this" on a film's page: the films whose TMDB overview is closest in the index, with a lift for shared
# TMDB keywords and genres. The overview, not the Wikipedia plot: a plot summary is full of names and places, so
# Akira came out next to Zatoichi. Keywords ("heist", "dystopia") say what a film is about without naming anyone.
# All of it is stored already, so a page asks no model.
SIMILAR_KEYWORD_WEIGHT = 0.6      # times the share of keywords two films have in common (0 to 1)
SIMILAR_GENRE_WEIGHT = 0.15       # times the share of genres in common: a tiebreak more than a signal
SIMILAR_MIN_SCORE = 0.44          # a match below this is shown only to make up SIMILAR_MIN_SHOWN. KPop Demon Hunters'
                                  # 4th and 5th (The Doom Generation, 0.42) fall below; The Seventh Seal's 5th
                                  # (Winter Light, 0.45) does not. 89% of films keep all five, 9% show three.
SIMILAR_MIN_SHOWN = 3


def similarity_index(catalog: pd.DataFrame, collection) -> dict:
    """What similar_films compares, for every film in the catalog: the embedding of its TMDB overview chunk from
    the index (unit length), its keywords, its genres and its TMDB page (titles that share one are parts of a series)."""
    rows = collection.get(where={"section_type": "tmdb_overview"}, include=["metadatas", "embeddings"])
    by_film: dict[str, list] = {}
    for metadata, embedding in zip(rows["metadatas"], rows["embeddings"]):
        if metadata.get("film_id"):
            by_film.setdefault(film_key(metadata["title"], metadata.get("year")), []).append(embedding)
    vectors = np.zeros((len(catalog), len(rows["embeddings"][0])))
    for i, key in enumerate(catalog.index):
        if key in by_film:
            mean = np.mean(by_film[key], axis=0)
            vectors[i] = mean / np.linalg.norm(mean)
    return {"keys": list(catalog.index), "vectors": vectors,
            "keywords": [set(values) - PICK_IGNORED for values in catalog["keywords"]],
            "genres": [set(values) for values in catalog["genres"]],
            "tmdb_url": catalog["tmdb_url"].tolist()}


def similar_films(index: dict, key: str, n: int = 5) -> list[str]:
    """The keys of the films most like this one (see similarity_index), closest first: up to n of them, fewer when
    the rest score below SIMILAR_MIN_SCORE, but at least SIMILAR_MIN_SHOWN."""
    if key not in index["keys"]:
        return []
    i = index["keys"].index(key)
    share = lambda mine, all_sets: np.array([len(mine & other) / len(mine | other) if mine | other else 0.0
                                             for other in all_sets])
    score = (index["vectors"] @ index["vectors"][i] + SIMILAR_KEYWORD_WEIGHT * share(index["keywords"][i], index["keywords"])
             + SIMILAR_GENRE_WEIGHT * share(index["genres"][i], index["genres"]))
    score[i] = -np.inf
    if isinstance(index["tmdb_url"][i], str):        # the other parts of a series share its overview: not a match
        score[[j for j, url in enumerate(index["tmdb_url"]) if url == index["tmdb_url"][i]]] = -np.inf
    best = [j for j in np.argsort(-score)[:n] if np.isfinite(score[j])]
    return [index["keys"][j] for rank, j in enumerate(best) if rank < SIMILAR_MIN_SHOWN or score[j] >= SIMILAR_MIN_SCORE]


def reasons_by_film(reply: dict, catalog: pd.DataFrame) -> dict[str, str]:
    """{film_key: why it is a good pick} for each pick in an answer, in the answer's order; the reason is empty
    when the answer gives none. A pick is matched to the retrieved chunk of the same title first, so that two
    films with one title (a remake, for example) resolve to the one the answer drew on."""
    by_title = {norm(chunk["metadata"].get("title", "")): chunk["metadata"] for chunk in reply.get("retrieved", [])
                if chunk["metadata"].get("film_id")}
    reasons = reply.get("reasons") or []
    found: dict[str, str] = {}
    for n, pick in enumerate(reply.get("picks", [])):
        meta = by_title.get(norm(pick))
        key = film_key(meta["title"], meta.get("year")) if meta else None
        if key not in catalog.index:
            same_title = catalog.index[catalog["sort_title"] == norm(pick)]
            key = same_title[0] if len(same_title) else None
        if key and key not in found:
            found[key] = reasons[n] if n < len(reasons) else ""
    return found


def films_in_reply(reply: dict, catalog: pd.DataFrame) -> list[str]:
    """The film_key of each pick in an answer (see reasons_by_film)."""
    return list(reasons_by_film(reply, catalog))


def sources_in_reply(reply: dict) -> list[dict]:
    """The chunks an answer cites, one per film and section: film title, section, source name and URL."""
    cited, seen, sources = set(reply.get("cited_ids", [])), set(), []
    for chunk in reply.get("retrieved", []):
        meta = chunk["metadata"]
        label = (meta.get("title"), meta.get("section"), meta.get("url"))
        if chunk["id"] in cited and meta.get("url") and label not in seen:
            seen.add(label)
            sources.append({"title": meta.get("title", ""), "section": meta.get("section", ""),
                            "source": {"wikipedia": "Wikipedia", "tmdb": "TMDB", "catalog": "Criterion list"}.get(meta.get("source"), meta.get("source", "")),
                            "url": latest_version(meta["url"])})
    return sources


STANDALONE_INSTRUCTIONS = """You turn the latest message of a conversation with a Criterion Collection film guide into one
question that can be understood without the conversation. Keep every constraint still in force from earlier turns
(decade, country, genre, director, runtime, mood) unless the latest message changes it. When the user asks for other or
different films, name the films already suggested so they can be avoided. If the latest message already stands on its
own, return it unchanged. Write only the question, in the user's words where possible.
Set new_films to true when the latest message asks for films beyond those already suggested (more, other, different,
similar or new picks), and to false when it asks about a film already suggested or about anything else."""

STANDALONE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["question", "new_films"],
                     "properties": {"question": {"type": "string"}, "new_films": {"type": "boolean"}}}


def standalone_question(question: str, history: list[dict], client: OpenAI | None = None,
                        turns: int = 6) -> tuple[str, bool, int, int]:
    """(the question rewritten to stand on its own, whether it asks for new films, input tokens, output tokens),
    so that a follow-up such as "something shorter?" reaches the pipeline with the earlier constraints. `history`
    holds dicts with a role ('user' or 'assistant') and the text; only the last `turns` messages are sent.
    No history, no call: a first question asks for new films by definition."""
    if not history:
        return question, True, 0, 0
    lines = [f"{'User' if m['role'] == 'user' else 'Guide'}: {m['text']}" for m in history[-turns:]]
    message = "Conversation:\n" + "\n".join(lines) + f"\n\nLatest message: {question}"
    reply, input_tokens, output_tokens = _ask_json(client or _openai(), STANDALONE_INSTRUCTIONS, message,
                                                   "standalone_question", STANDALONE_SCHEMA)
    return reply["question"].strip() or question, reply["new_films"], input_tokens, output_tokens

