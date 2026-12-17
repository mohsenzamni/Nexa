# Nexa

## Project structure

- `nexa/storage.py` implements knowledge spaces, sources, chunks, SQLite
  persistence, FTS5 indexing, explicit space-scoped search, conversations,
  compaction summaries, and provenance-linked scoped memory.
- `nexa/evaluation.py` validates the versioned retrieval dataset and runs the
  local lexical baseline with reproducibility metadata.
- `nexa/conversations.py` adds a bounded read-only conversation boundary with
  explicit provider consent, explicit space selection, visible search calls,
  and retrieved-passage citation validation.
- `evaluation/data/retrieval-v1.json` contains the synthetic corpus and labeled
  retrieval cases.
- `tests/test_storage.py` and `tests/test_evaluation.py` verify storage,
  isolation, validation, metrics, and repeatability behavior.
- `AGENTS.md` gives coding agents repository conventions and implementation
  boundaries.

For exact setup and development commands, see "Run the current baseline" below
and the repository's `AGENTS.md`.

Nexa is a personal knowledge and document intelligence assistant. This document
records the initial product and technical design and the first implementation
phase. The design is a starting point for Product Owner review, not a claim that
all proposed capabilities are implemented.

## Product scope

Nexa helps an individual collect documents and web articles, organize them into
isolated knowledge spaces, and ask questions with inspectable evidence. It
should support study, work, project documentation, summaries, and comparisons
over time. An answer must distinguish cited facts, labeled inferences, and
information not found; it must not invent citations or report unexecuted actions.

### Proposed MVP

- Create, rename, and delete spaces; inspect and delete their sources and
  conversations. Searches and chats use one explicitly selected space by default.
  Cross-space retrieval requires an explicit selection of each additional space
  for that request, never an implicit fallback.
- Ingest text, Markdown, text-based PDF, and public HTTP(S) article URLs. Show
  ingestion status, errors, source metadata, and extracted text. Scanned PDFs,
  authentication-protected pages, and unsupported or failed extraction must be
  reported rather than silently treated as successful.
- Search source passages and ask questions, summarize, or compare sources.
  Answers link each factual claim to real passages, with document title and
  page where available, or URL and passage for web sources. Users can inspect
  the original source or extracted passage.
- Retain conversations and explicitly scoped, provenance-linked memory across
  sessions. Let users inspect and delete memory. Use bounded context and
  conversation compaction without silently promoting a summary to source
  evidence.
- Provide a bounded agent that can choose to search, retrieve permitted memory,
  or answer/abstain. Tool use and failures are visible; tools cannot modify or
  delete data on the agent's behalf. User-initiated writes require explicit UI
  actions.
- Include a reproducible evaluation suite and local report covering retrieval,
  answers, citations, agent behavior, memory, context, end-to-end outcomes, and
  failures. Reports distinguish measured results from targets and show run
  configuration.

Out of MVP: multi-user accounts and sharing, mobile clients, collaboration,
automatic crawling, OCR, arbitrary agent browsing or code execution, autonomous
writes, and enterprise-scale deployment. These can be reconsidered based on
evidence rather than built in advance.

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
| Web/API | FastAPI provides typed request validation, an explicit API, and common Python tooling; Django provides more built-in administration but more framework surface for this single-user MVP; a minimal framework offers less structure. | FastAPI with server-rendered templates; keep domain logic independent of HTTP. |
| Storage | SQLite is local, transactional, inexpensive, and supports full-text search; PostgreSQL offers stronger concurrent and multi-user operations but adds a service; a vector database adds operational cost. | SQLite with FTS5, plus local source files in an application data directory. Define repository interfaces and migrations for a future database. Verify FTS5 availability at setup. |
| Retrieval | Lexical search is cheap, inspectable, and a strong exact-match baseline; dense embeddings can improve semantic recall but require a model, indexing, cost, and privacy choices. | Start with scoped FTS5 retrieval and evaluate it; add hybrid semantic retrieval only if measured gains justify its cost. |
| Model and agent | Hosted APIs offer capable models but have ongoing cost and data-transfer implications; local models improve control but vary in hardware needs and quality. A full agent framework adds abstraction; a custom unbounded agent increases risk. | A small provider interface and bounded tool-calling loop with explicit limits; configure a provider only after consent. Evaluate provider/model and prompts rather than hard-coding claims about quality. |
| Background processing | A task queue supports scale but adds infrastructure; synchronous work is simpler but can block requests. | Initially process ingestion as bounded local background work with persisted status and restart recovery; adopt a durable queue if measurements require it. |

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
Run the focused automated tests with `python -m unittest discover -s tests`.
These measurements describe only the included synthetic retrieval cases; they
are not production quality guarantees.

## Incremental roadmap and risks

1. **Discovery and approval:** review this scope, assumptions, stack, privacy
   choices, and evaluation plan. No application implementation before approval.
2. **Foundation and evaluation:** runnable local skeleton, storage/migrations,
   scoped spaces, synthetic dataset, baseline runner, and security tests.
3. **Ingestion and retrieval:** supported files/URLs, provenance, indexing,
   scoped search, error handling, and retrieval baseline report.
4. **Grounded conversations:** provider consent/configuration, citations,
   bounded read-only tools, abstention, and end-to-end evaluation.
5. **Memory and context:** inspectable scoped memory, compaction, deletion
   propagation, long-context and isolation evaluations.
6. **Hardening:** usability, backups, resource limits, threat review, repeatable
   reports, and regression tests; improve using observed failures.

Each phase keeps the application runnable, documents decisions and limitations,
and runs relevant tests and evaluations before advancing. Major risks are
cross-space leakage, prompt injection, SSRF, unsupported or misleading answers,
lost provenance during compaction/deletion, provider privacy/cost, unreliable
extraction, and unrepresentative evaluation. The controls and measurements
above mitigate these risks but require verification during implementation.
