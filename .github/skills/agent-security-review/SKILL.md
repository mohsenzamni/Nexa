---
name: agent-security-review
description: Review Nexa agent, retrieval, ingestion, memory, and model-provider changes for trust-boundary and privacy regressions.
---

# Nexa agent security review

Use this skill when implementing or reviewing changes that affect agent tools,
retrieval, ingestion, citations, memory, conversation context, or model
providers. Read `AGENTS.md` and the relevant implementation and tests first.
Distinguish verified behavior from intended controls.

## Review workflow

1. Trace user input and untrusted data from ingestion through storage, retrieval,
   tool execution, provider requests, answer rendering, and deletion. Examine
   only the boundaries relevant to the change.
2. Verify that every search, memory lookup, and citation remains within the
   spaces explicitly selected for the request. Empty or unknown scopes must
   fail closed, and model-supplied arguments must not expand the scope.
3. Check that external provider calls require explicit consent and send only
   the intended context. Check configuration, errors, logs, and tests for
   exposed keys or sensitive content.
4. Treat documents, web pages, tool results, memory, and model responses as
   untrusted. Check that prompt-injection content cannot change scope, grant
   permissions, or cause unauthorized actions.
5. Verify that agent tools are allowlisted, read-only, bounded, and visibly
   recorded only when actually executed. Check validation, failure paths,
   termination limits, and timeouts.
6. Check citations against passages actually retrieved in the current request
   and permitted scope. Check missing evidence and invalid citations; do not
   equate a valid identifier with proof that a claim is supported.
7. Check that memory and summaries retain their scope and provenance and are
   not treated as source evidence. Verify relevant deletion propagation.
8. For URL ingestion, check schemes, credentials, public addresses, every
   redirect, connection-time destination enforcement, and resource limits.
   DNS validation alone does not prevent rebinding.
9. Add or run focused tests for affected boundaries, including adversarial
   inputs and explicit failure paths. Mock provider and network calls; do not
   require real secrets or external services.

Report concrete findings with affected locations and evidence. State any
unverified behavior or remaining limitations rather than claiming assurance.
