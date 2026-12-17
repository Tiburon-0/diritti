# Diritti: a RAG assistant for fundamental rights in Italy

**COMP 4451, Project 4 (RAG System)**

Diritti answers questions in *English* or *Italian* about fundamental rights in Italy, using three
official Italian-language documents. Answers cite the article they come from, and the app shows
the retrieved passages and a 3-D view of where they sit in embedding space.

*General information from official texts, not legal advice.*

## Authors and contributions

| Name         | Contributions                                                                                                                       |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| Terry Harris | Corpus selection, PDF parsing, chunking, Chroma indexing, retrieval, prompts and safety check, memory, Gradio UI, 3-D visualization |

## How to run

**The file to run is `diritti_app.py`.**

1. Create a `.env` file in this folder (or any parent folder) containing `OPENROUTER_API_KEY=sk-or-...`
2. From this folder, run:
   ```bash
   uv sync
   uv run python diritti_app.py
   ```
3. Open http://127.0.0.1:7860

The first run embeds the 31 chunks into `chroma_db/` (a few seconds; a fraction of a cent).
Later runs reuse the embeddings. If you change the chunking settings, delete `chroma_db/` first.

## Documents (`documents/`)

| Short name   | Document                                                                                                                                               | Articles used                                                   |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- |
| Costituzione | Costituzione della Repubblica Italiana ([source](https://www.cortecostituzionale.it/documenti/download/pdf/Costituzione_della_Repubblica_italiana.pdf)) | Art. 1–54 (Principi fondamentali + Parte I: rights and duties) |
| Carta UE     | Carta dei diritti fondamentali dell'Unione europea ([source](https://eur-lex.europa.eu/legal-content/IT/TXT/?uri=CELEX:12016P/TXT))                     | Art. 1–54                                                      |
| DUDU         | Dichiarazione universale dei diritti umani ([source](https://www.ohchr.org/en/human-rights/universal-declaration/translations/italian-italiano))        | Art. 1–30                                                      |

All three are official texts that may be freely reused (Italian legislative texts are excluded from
copyright under L. 633/1941, art. 5; the EU and UN texts may be reproduced with attribution).

## How it works

`diritti_app.py` is organized in the same steps as the Week 8 RAG notes:

1. **Document processing.** PyMuPDF extracts the text. Page numbers, the EU Official Journal
   footer and the Constitution's footnotes are removed. The text is then split into articles at
   each `Art. 13.` / `Articolo 13` heading.

![split on text](assets/split_on_text-footnote-number-concatenation.png)

2. **Chunking.** Chunks are built from **whole articles**, not fixed character counts. Articles are
   added to a chunk until the next one surpasses **700 tokens** (counted with `tiktoken`).
   **Overlap:** each new chunk starts with the last article of the previous chunk, so an idea at a
   boundary is in both. This gives 31 chunks (235–738 tokens, average 590). A few are under 500 because articles are never split.
3. **Vector store.** Chunks are embedded with `text-embedding-3-small` (512 dimensions) and stored
   in a persistent Chroma collection (cosine distance) with an ID (`Costituzione__3`), the text,
   and metadata: `source`, `articles`, `first_article`, `last_article`, `chunk_idx`, `n_tokens`.
4. **Safety check.** Before anything else, `gpt-4o-mini` labels each message `ON_TOPIC`,
   `OFF_TOPIC` or `UNSAFE`. Off-topic and unsafe messages (including prompt-injection attempts)
   get a fixed reply and never reach retrieval.
5. **Retrieval.** Chroma returns the top 4 chunks by similarity. For follow-up questions, the
   previous question is added to the search so "does that apply to foreigners?" still finds the
   right article.
6. **Generation.** The system prompt restricts `gpt-4o-mini` to the retrieved excerpts: cite
   every claim as (Costituzione, Art. 13), quote the Italian word for word with a translation,
   keep the article's conditions, say who holds the right, and say so when the documents don't
   answer.
7. **Memory.** The last 6 messages of the conversation are sent with each question, so users can
   ask for clarification, a shorter version or a translation of an earlier answer.
8. **Gradio UI.** Chat on the left; on the right, a **Sources** tab with each retrieved chunk and
   its cosine distance, and an **Embedding space (3-D)** tab.

![search and seizure gradio](assets/search_and_seizure_gradio.png)

9. **3-D visualization.** PCA reduces all chunk vectors to 3-D (colored by document). After a
   question, the question appears as a ◆, the retrieved chunks are labeled #1–#4, and dashed
   lines connect them. Hovering shows a preview of the chunk and its exact cosine distance.
   PCA is used instead of UMAP because it can place the new question point in the same space.

![search and seizure plot](assets/search_and_seizure_plot.png)

## Known limitations

- Preambles are not indexed; only numbered articles are.
- The documents cover fundamental rights, not detailed laws (permits, tax rates, procedures).
- `gpt-4o-mini` sometimes echoes the user's wording (e.g. "warrant") or states an inference too
  confidently. Always check the cited article in the Sources tab.

## Tradeoffs

- PyMuPDF, instead of Docling
- While robust in performance, Docling is not needed. The documents used for this architecture are digitally-generated, well-structured PDFs, as they are government documents meant to be consumed by the layperson. Additionally, these documents do not include any of the features that would justify usage of a more complex framework such as Docling.
