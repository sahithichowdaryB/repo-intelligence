# AI Code Intelligence & Token Optimization Platform

## Project Overview

This project is an internal engineering platform designed to reduce unnecessary Large Language Model (LLM) token consumption during software development workflows.

Current AI coding assistants often send large portions of repositories to LLMs even for simple questions such as:

- "What does this function do?"
- "Where is this API used?"
- "Explain the authentication flow"
- "Which modules depend on this service?"
- "Where is JWT validation implemented?"

This repeatedly consumes large amounts of tokens for information that already exists in the codebase.

The goal of this project is to extract repository knowledge once and reuse it repeatedly instead of repeatedly sending large context windows to models like Claude.

---

## Problem Statement

LLMs provide high value for:

- code generation
- architecture reasoning
- debugging
- refactoring

However, many requests are retrieval problems rather than reasoning problems.

Examples:

### Low-value LLM usage

- explaining functions
- locating code usage
- finding dependencies
- summarizing modules
- onboarding questions

These should be answered without repeatedly sending large repository contexts.

---

## Solution

Build an AI-powered code intelligence layer that:

1. Understands a repository
2. Extracts structured knowledge
3. Creates semantic representations
4. Builds dependency relationships
5. Stores reusable summaries
6. Retrieves only relevant context
7. Calls LLMs only when required

---

## Main Objective

Reduce:

- token usage
- repeated context transmission
- API cost
- latency

Increase:

- developer productivity
- repository understanding
- onboarding speed
- context quality

---

## Core Architecture

Repository
↓
Parser + AST Analysis
↓
Metadata Extraction
↓
Embeddings Generation
↓
Vector Database
↓
Knowledge Graph
↓
Semantic Retrieval Engine
↓
Context Builder
↓
LLM (only when necessary)

---

## Core Features

### Repository Ingestion

Parse repository structure and extract:

- functions
- classes
- imports
- comments
- dependencies
- APIs

---

### Semantic Search

Allow developers to ask:

- "Where is authentication logic implemented?"
- "Find payment retry flow"
- "Which services use Redis?"

without scanning the repository manually.

---

### Dependency Graph

Build relationships between:

- modules
- services
- APIs
- functions
- classes

---

### Auto Documentation

Generate reusable summaries:

- function summaries
- module summaries
- architecture summaries

---

### Context Optimization Engine

Before calling an LLM:

- retrieve relevant information
- remove unnecessary files
- compress context
- rank relevance

---

### Smart LLM Invocation

Use LLM only for:

- code generation
- architecture decisions
- complex reasoning
- refactoring

Avoid LLM calls for:

- code lookup
- dependency tracing
- repeated explanations

---

## Technology Stack

### Backend

- Python
- FastAPI

### Parsing

- Tree-sitter (`TreeSitterParser`) — function/class/import extraction

### Graph storage

- Neo4j — dependency graphs from `POST /api/v1/graph/build` (`NEO4J_ENABLED=false` uses in-memory store for tests)

### Embeddings

- Sentence Transformers
- BGE models

### Vector Database

- Qdrant

### Graph Database

- Neo4j (function call + import graphs; vectors remain in Qdrant)

### Storage

- PostgreSQL

### Cache

- Redis

### Frontend

- Next.js
- React

### Containerization

- Docker

---

## Development Roadmap

### Phase 1

Repository parsing

Deliverables:

- AST extraction
- function metadata extraction
- repository scanning

---

### Phase 2

Embeddings + semantic search

Deliverables:

- vector generation
- semantic retrieval

---

### Phase 3

Knowledge graph

Deliverables:

- dependency graph
- relationship mapping

---

### Phase 4

Context optimization

Deliverables:

- relevance ranking
- context compression
- retrieval pipeline

---

### Phase 5

LLM integration

Deliverables:

- optimized Claude context generation

---

## Success Metrics

The project succeeds if:

- 70–80% of repository questions can be answered without an LLM
- token consumption decreases significantly
- unnecessary repository context transmission is reduced
- developers receive faster responses

---

## Non Goals

Do NOT build:

- a generic chatbot
- a multi-agent system
- autonomous coding agents initially
- model training pipelines
- fine-tuning infrastructure

---

## Guiding Principle

Extract repository knowledge once.
Reuse it many times.

Do not repeatedly pay for the same context.