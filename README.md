# Verification-First AI Exam Compiler

This project is a prototype for producing competitive-exam questions that are
**verified before publication**. An LLM may propose a question, but it never
decides that the question is correct. Publication depends on independent
verification evidence and a conservative decision gate.

## Goal

Build an exam-generation pipeline in which unsupported claims of correctness
cannot become published questions. Every decision must be traceable to the
candidate, its syllabus context, independent verifier reports, and the
Verification Firewall decision.

## How it works

```text
Syllabus + blueprint
        |
        v
Candidate generation + routing classification
        |
        +--> Verification Agent A --+
        |                           |
        +--> Verification Agent B --+--> Verification Firewall
                                              |
                                    ACCEPT / REJECT / ABSTAIN
                                              |
                                       JSON audit record
```

The verification agents receive the candidate question and syllabus context,
but never the generator's proposed answer, generated solution, or each other's
reports.

The Firewall accepts only when both agents provide complete evidence, agree on
the selected answer, find the question uniquely solvable, and find it aligned
with the syllabus. Missing, malformed, or inconclusive evidence produces
**ABSTAIN**. Definite defects or disagreement produce **REJECT**.

## Current capabilities

- Syllabus compilation and validation
- Blueprint generation
- Candidate MCQ generation and domain classification
- Two independent LLM verification agents
- Ambiguity/sufficiency and semantic syllabus checks
- Conservative ACCEPT / REJECT / ABSTAIN decisions
- Structured-output guards for blank, malformed, and truncated verifier output
- JSON audit/provenance records for each batch candidate

The repository currently focuses on a local Ollama workflow using `qwen3:4b`.

## Setup

Prerequisites:

- Python 3.11+
- [Ollama](https://ollama.com/) running locally
- The `qwen3:4b` model available in Ollama

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optionally create `.env` with local-model settings:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen3:4b
OLLAMA_HOST=http://localhost:11434
OLLAMA_NUM_PREDICT=1800
```

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Run the multi-domain experiment

Run it as a module from the repository root so imports resolve correctly.
UTF-8 output avoids Windows console errors for scientific symbols.

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -m experiments.test_multidomain_batch
```

The experiment generates six candidates across Physics, Chemistry, and
Biology, verifies each candidate with both agents, then prints the Firewall
decision.

## Audit records

Each experiment run writes one JSON record per candidate to `data/audit/`.
These generated files are intentionally ignored by Git.

An audit record contains:

- Candidate question and generation provenance
- Syllabus context and routing classification
- Both independent verifier reports, when available
- Verifier failures, when a report could not be produced
- Firewall version, decision, passing evidence, and critical failures
- UTC timestamp and runtime

## Deliberate non-features

The project does not use regex or fuzzy matching to force verifier answers to
agree, and it does not add a mechanical MCQ-format validator. Those shortcuts
would create the appearance of confidence without supplying independent
correctness evidence.

## Next milestones

- Deterministic numerical and unit validators
- Duplicate detection
- Durable audit storage and query tools
- Paper optimization and rendering for accepted questions only
