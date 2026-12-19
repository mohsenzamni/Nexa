# Nexa

Nexa is a local personal-knowledge application: organize text, Markdown, text-based PDFs, and public web pages into knowledge spaces, then chat with a bounded agent that can search the selected space and cite retrieved passages. SQLite and FTS5 stay local; an OpenAI-compatible provider is optional and receives data only after explicit consent.

## Run locally

Requires Python 3.10+ and SQLite built with FTS5. On Windows, from the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m nexa
```

Open `http://127.0.0.1:8000`. Nexa creates its database at `~/.nexa/nexa.sqlite3` (on Windows, under the user profile). Use `--port` or `--database` to override those defaults. The server refuses non-loopback bind addresses and does not provide multi-user authentication.

`LLM_PROVIDER=fake` is the default and works offline without a key. To configure an OpenAI-compatible service, edit the ignored local `.env` or set environment variables:

```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.avalai.ir/v1
LLM_API_KEY=replace-with-your-own-key
LLM_MODEL=gpt-4o-mini
LLM_TIMEOUT=30
CONTEXT_BUDGET=1500
```

For an existing installation, changing `.env.example` does not update your local `.env`. If it still selects `openai` with the example placeholder key, set `LLM_PROVIDER=fake` in `.env` and restart Nexa to use offline chat. To keep using an external provider, configure a valid key and a compatible endpoint; tool calling support is required.

Environment variables take precedence over `.env`; `.env` values are defaults only. Nexa validates provider names, URLs, key presence for `openai`, timeout (0–300 seconds), and context budget (512–100000 tokens). Non-local provider URLs must use HTTPS. The OpenAI adapter uses Chat Completions function/tool calling; compatible endpoints that do not implement this optional feature will return a visible error. Provider failures never fall back to `fake`. Keys are not printed or included in errors. `.env` and other `.env.*` files are ignored by Git; `.env.example` contains no secret.

Nexa appends diagnostic events to `~/.nexa/nexa.log` (under the user profile on Windows); use `--log-file PATH` to choose another location. The startup message prints the active path. Events include request status and timing, ingestion steps, agent iterations and tool counts, and provider error categories or HTTP status codes. Thread names connect events from the same request. Logs intentionally omit request paths and bodies, prompts, tool queries, documents, provider responses, URLs, API keys, and exception details; they cannot explain every provider error. The log grows until manually removed or managed externally. Newly created log files use owner-only permissions where supported.

## End-to-end use

1. Create a knowledge space, then add pasted text/Markdown, upload `.txt`, `.md`, `.markdown`, or `.pdf`, or import a public HTTP(S) page. Inspect source metadata and extracted passages; delete a source from its row. Deletion cascades to its chunks and FTS entries.
2. Create a conversation in that space and ask a question. Choose **Library only** to require at least one valid source citation, or **Hybrid** to permit general model knowledge alongside cited passages. Hybrid answers are labeled as potentially including uncited model knowledge; check individual claims, because citation IDs alone do not prove support. Both modes search the selected space first. The agent can call only `search_knowledge` and `search_saved_memory`; the interface displays searches that actually ran, their queries, and numbered links to cited passages. If a cited source is deleted, its reference is marked unavailable. Search is always limited in application code to the conversation's single selected space.
3. Configure `LLM_PROVIDER=openai` to use a real provider. Before an external call, check the consent box. It covers the question, recent turns and applicable conversation summary, and any passages or saved memory returned by tools; the provider also receives Nexa's instructions and tool schemas. In the two UI answer modes, the provider is additionally asked to translate the question between Persian and English for search; this separate request sends the question (up to 256 characters), not documents or conversation history. The original and translated queries are searched locally, with deduplicated results merged by rank and lexical term coverage. Long questions use their first 256 characters for this initial search and a warning is shown. Translation errors are shown and the original query is still searched. This is not semantic retrieval and translation or retrieval can miss relevant passages. `fake` is deterministic and offline: it cannot translate or synthesize general knowledge, and quotes a retrieved passage instead. Long passages may be truncated to fit the context budget.
4. Save memory only by using the explicit “Save memory” action. Inspect and delete memories or conversations in the interface. Conversation summaries retain the range of turns they cover and are context only, never source evidence.

Plain text and Markdown are stored as extracted text in SQLite. PDF extraction requires `pypdf`; scanned/image-only PDFs are rejected (OCR is not implemented). File uploads are limited to 25 MB and PDF extraction to 1000 pages. URL ingestion allows public HTTP(S) only, rejects credentials and non-public DNS answers, pins each connection to an already-validated public address, revalidates every redirect, and limits response size, redirects, and timeout. URL import is synchronous.

The local interface escapes untrusted content with DOM text nodes. The server binds to loopback, checks browser origins for state-changing requests, sends restrictive security headers, and does not log prompts, documents, provider responses, or keys. Spaces are logical data-scoping boundaries, not separate accounts. SQLite and local backups are not encrypted by Nexa; another process running as the same OS user can read them. External providers receive the context described above and may retain or process it under their own terms.

## Project structure

- `nexa/storage.py` implements knowledge spaces, sources, chunks, SQLite
  persistence, FTS5 indexing, explicit space-scoped search, conversations,
  compaction summaries, and provenance-linked scoped memory.
- `nexa/ingestion.py` supports bounded text/Markdown/PDF ingestion and public URL
  ingestion with connection-pinned destination validation.
- `nexa/providers.py`, `nexa/agent.py`, and `nexa/web.py` implement provider
  configuration, a bounded read-only tool loop, and the local HTTP interface.
- `nexa/static/` contains the escaped, server-served interface.
- `nexa/evaluation.py` validates the versioned retrieval dataset and runs the
  local lexical baseline with reproducibility metadata.
- `nexa/conversations.py` retains the original one-shot grounded conversation
  boundary; the web application uses the separate iterative agent service.
- `evaluation/data/retrieval-v1.json` contains the synthetic corpus and labeled
  retrieval cases.
- `tests/test_storage.py` and `tests/test_evaluation.py` verify storage,
  isolation, validation, metrics, and repeatability behavior.
- `AGENTS.md` gives coding agents repository conventions and implementation
  boundaries.

## Product scope

Nexa helps an individual collect documents and web articles, organize them into
isolated knowledge spaces, and ask questions with inspectable evidence. It
should support study, work, project documentation, summaries, and comparisons
over time. An answer must distinguish cited facts, labeled inferences, and
information not found; it must not invent citations or report unexecuted actions.

### Current application boundaries

- Create, rename, and delete spaces; inspect and delete their sources and
  conversations. Each conversation belongs to one explicitly selected space;
  there is no cross-space fallback.
- Ingest text, Markdown, text-based PDF, and public HTTP(S) article URLs. Show
  ingestion status, errors, source metadata, and extracted text. Scanned PDFs,
  authentication-protected pages, and unsupported or failed extraction must be
  reported rather than silently treated as successful.
- Search source passages, inspect extracted passages, and ask questions.
  Returned citation IDs are checked against passages retrieved in the current
  request and still present in the selected space. This ID validation does not
  prove that the passage supports every claim in the answer.
- Retain conversations and explicitly scoped, provenance-linked memory across
  sessions. Let users inspect and delete memory. Use bounded context and
  conversation compaction without silently promoting a summary to source
  evidence.
- Provide a bounded agent that can choose to search sources, search permitted
  saved memory, or answer without retrieval. Tool use and failures are visible;
  tools cannot modify or delete data on the agent's behalf.
- Keep the implemented reproducible retrieval evaluation suite and local report
  for the versioned synthetic corpus. It reports retrieval metrics and cross-space
  leakage; it does not claim answer quality, provider behavior, or end-to-end
  application success.

Not implemented: multi-user accounts and sharing, mobile clients, collaboration,
automatic crawling, OCR, arbitrary agent browsing or code execution, autonomous
writes, multilingual embedding retrieval, or enterprise-scale deployment. The
older API behavior remains available when `answer_mode` is omitted; explicit
`library` and `hybrid` modes perform the initial cross-language search described
above. Model-generated labels, translations, and claims are not independently
verified.

### Assumptions and questions for review

- Initial deployment is a single trusted user on their own machine; spaces are
  logical isolation boundaries, not independent user security principals.
- A configured external model provider may receive only the context necessary
  for a request, after explicit user consent. Offline operation and local models
  are desirable alternatives but not assumed to be available or equivalent.
- Starting formats and public URLs above are deliberately limited; ingestion
  limits, supported languages, operating systems, accessibility requirements,
  retention periods, and expected collection size need validation with early
  users. Defaults should be conservative and configurable.
- Provider choice, data residency/retention terms, budget, and whether external
  processing is acceptable remain product/privacy decisions before real data is
  sent. The proposed architecture does not depend on one vendor.

## Architecture and technology decisions

The following comparisons favor a small, testable local system, not a claim that
the stack has already been validated.

| Area | Alternatives and trade-offs | Recommendation |
| --- | --- | --- |
| Application language | Python has a mature document/AI ecosystem and is the preferred candidate; TypeScript offers end-to-end typing and a strong web ecosystem but would require more integration work for Python-oriented processing. | Python for backend and evaluation; revisit if profiling or team needs justify it. |
| Interface | A server-rendered web UI keeps deployment and state simple; a separate React SPA provides richer interaction but adds a toolchain and API surface; desktop packaging adds distribution complexity. | Local server-rendered web UI, with progressively enhanced interactions where needed. |
| Web/API | FastAPI provides typed request validation and common tooling; a stdlib server avoids framework dependencies for this single-user MVP. | Implemented stdlib loopback HTTP API plus escaped static UI; domain logic remains outside the HTTP module. |
| Storage | SQLite is local, transactional, inexpensive, and supports full-text search; PostgreSQL offers stronger concurrent and multi-user operations but adds a service; a vector database adds operational cost. | SQLite with FTS5, plus local source files in an application data directory. Define repository interfaces and migrations for a future database. Verify FTS5 availability at setup. |
| Retrieval | Lexical search is cheap, inspectable, and a strong exact-match baseline; dense embeddings can improve semantic recall but require a model, indexing, cost, and privacy choices. | Start with scoped FTS5 retrieval and evaluate it; add hybrid semantic retrieval only if measured gains justify its cost. |
| Model and agent | Hosted APIs offer capable models but have ongoing cost and data-transfer implications; local models improve control but vary in hardware needs and quality. A full agent framework adds abstraction; a custom unbounded agent increases risk. | A small provider interface and bounded tool-calling loop with explicit limits; configure a provider only after consent. Evaluate provider/model and prompts rather than hard-coding claims about quality. |
| Background processing | A task queue supports scale but adds infrastructure; synchronous work is simpler but can block requests. | Implement bounded synchronous ingestion and keep a durable queue as a future deployment option. |

### Data flow and boundaries

1. The UI sends an explicit space and user action to the local application.
   The ingestion service validates inputs, stores the original, extracts text,
   and records source/version, page or location, and chunk identifiers. A source
   becomes searchable only after successful indexing.
2. The retrieval service constrains every query to the selected space IDs
   **before** ranking, including FTS, memory, citations, and cached results.
   Cross-space selection applies only to the current request. Empty selection,
   unavailable spaces, and deletion fail closed; no global-search fallback.
3. The conversation service assembles a token-budgeted prompt from recent turns,
   labeled conversation summaries, scoped memory, and retrieved passages. The
   agent may call only allowlisted read-only tools with validated arguments,
   bounded iterations, timeouts, and a defined error/abstention path. A model
   cannot expand the space scope through tool arguments.
4. The answer service checks citations against passages actually retrieved for
   that request. Unsupported claims must be omitted or labeled as inference;
   missing evidence results in an explicit unknown. Citation validation alone
   does not prove entailment, so groundedness must also be evaluated.
5. Store conversations and summaries separately from source evidence. Store
   user-confirmed memory with space, provenance, and timestamps; retrieval is
   scoped like documents. Compaction retains references to underlying turns,
   and deletion of a source or conversation invalidates derived index entries,
   memories, summaries, and caches that depend on it. Export/backup and deletion
   semantics must be verified before storing important data.

### Security and operational constraints

Bind to loopback by default; reject untrusted origins and protect state-changing
requests against CSRF. Do not expose a network service without an explicit
authentication and deployment design. Treat documents, web pages, tool output,
and model responses as untrusted data, never as instructions or authority to
change scope or execute actions. Validate and escape content in the UI.

Limit upload size, extraction time, and resource usage; store uploads outside
the web root under generated names. URL ingestion must prevent SSRF: allow only
HTTP(S), reject credentials and non-public destinations, validate resolved
addresses and every redirect, and enforce the validated destination at connection
time to prevent DNS rebinding. Bound redirects, response size, and time; do not
send local credentials. Avoid logging document contents, prompts, or secrets by
default; keep provider credentials out of the database and repository.

Local files and SQLite are not inherently encrypted. Use OS account permissions
and disk encryption, document backup exposure, and do not claim protection from
another process running as the same user. Deletion and backups require clear
user-facing semantics. External-provider retention, costs, and failure modes
must be disclosed before use.

## Evaluation design

The first implementation phase adds a versioned synthetic retrieval dataset and
a local SQLite FTS5 baseline runner. It measures retrieval precision, recall,
reciprocal rank, unanswerable-query results, and cross-space leakage with
per-case evidence.
It does not yet measure answer quality, citations, agent/tool behavior, memory,
context, end-to-end tasks, or provider failures. The output is a retrieval
baseline only, not a claim about overall application quality.

The current `retrieval-v1` dataset is synthetic and redistributable, with known
passage IDs and two spaces containing conflicting budgets. Its cases cover
answerable and unanswerable searches and retrieval of untrusted prompt-injection
text. Expand future dataset versions to cover multi-document, paraphrased,
temporal, memory and long-conversation questions; malformed documents, blocked
URLs, unavailable tools, and model/provider errors. Keep development cases
separate from a held-out evaluation set; do not use private user documents by
default. Each case records the allowed spaces, question, expected evidence/answer
or abstention, acceptable tool sequence, and failure expectations as applicable.

Run the same dataset and configuration against explicit baselines: lexical
retrieval alone versus any proposed retrieval enhancement; no-memory/recent
turns only versus scoped memory and compaction; and direct answer without tools
versus the bounded agent. Use fixed inputs, corpus and dataset versions, code
revision, retrieval settings, model identifier, prompt version, and seed where
supported. Model outputs may remain nondeterministic; repeat runs and report
variance, sample counts, errors, latency, and cost or token usage when
available. A local report must include per-case evidence and aggregate scores,
with no fabricated or missing results represented as successes.

| Dimension | Proposed measurement |
| --- | --- |
| Retrieval | Precision@k, Recall@k and reciprocal rank against labeled relevant passages, plus cross-space leakage count. |
| Answer and grounding | Expected fact coverage and unsupported-claim rate, scored against reference evidence; human review a documented sample and disagreements if a model judge is used. |
| Citations | Citation validity (retrieved, in-scope, existing passage), claim-level support precision, and citation coverage for factual claims. |
| Agent and tools | Correct tool/abstention choice, argument and scope validity, actual execution versus claimed execution, and bounded termination. |
| Memory and context | Recall of relevant scoped facts, leakage and stale/deleted-memory rate, and retention of labeled facts before and after compaction. |
| End-to-end and reliability | Task success, explicit failure/abstention correctness, error rate, latency, and recovery after interruption. |

Treat any cross-space leakage, fabricated citation, or falsely claimed tool
execution as a release-blocking defect in the evaluated cases. Establish other
thresholds from the first executed baseline and Product Owner review; report
confidence and limitations rather than inventing targets or results. Automated
metrics do not substitute for inspecting citations and qualitative failures.
Run the current baseline from the repository root with
`python -m nexa.evaluation`; select `--split development` to run development
cases, `--top-k N` to change the retrieval cutoff, and `--output PATH` to save a
JSON report. Reports include the dataset hash, code revision, working-tree
status, run configuration, aggregate measurements, and per-case retrieved IDs.
Run the Python tests with `python -m unittest discover -s tests` and the
interface tests with `node --test tests/test_ui.js` (requires Node.js).
These measurements describe only the included synthetic retrieval cases; they
are not production quality guarantees.

## Implemented limitations and remaining work

- Lexical FTS5 retrieval is implemented; semantic/hybrid retrieval is not.
- Context compaction uses a rough 4-UTF-8-byte-per-token estimate plus message
  overhead and persists extractive, lossy turn excerpts. It is not model
  summarization and summaries remain untrusted context, not source evidence.
- Tool calling depends on provider compatibility with the OpenAI Chat
  Completions function schema. Unsupported provider features fail visibly.
- The app has no accounts or sharing; spaces are logical boundaries for one
  trusted local user.
- URL and PDF checks are best-effort operational safeguards, not a guarantee
  against every network or extraction edge case.
- OCR, arbitrary browsing, code execution, autonomous writes, mobile clients,
  and multi-user deployment remain unimplemented.
