# 🧠 AI-Powered RAG Microservices Platform

> **Legacy implementation — start with the Python version:** This repository preserves the original Java/Spring Boot implementation for reference. The current, actively measured Python implementation is **[AI-RAG-Services](https://github.com/Tamilselvan-19/AI-RAG-Services)** — see its README results table for the labeled retrieval evaluation, chunk/threshold/backend experiments, OCR measurements, and failure analysis. Please use that repository for new work.

<div align="center">

![Java](https://img.shields.io/badge/Java-21-ED8B00?style=for-the-badge&logo=openjdk&logoColor=white)
![Spring Boot](https://img.shields.io/badge/Spring%20Boot-4.1.0-6DB33F?style=for-the-badge&logo=springboot&logoColor=white)
![Spring AI](https://img.shields.io/badge/Spring%20AI-2.0.0-6DB33F?style=for-the-badge)
![Kafka](https://img.shields.io/badge/Kafka-Event%20Streaming-231F20?style=for-the-badge&logo=apachekafka&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-Persistence-4479A1?style=for-the-badge&logo=mysql&logoColor=white)


**An enterprise-style AI agent orchestration platform built with Spring Boot + Spring AI — combining intent-based RAG routing, local embeddings, JWT security, Kafka event streaming, and resilient LLM calls behind a clean REST API.**

[Features](#-features) · [Architecture](#-architecture) · [Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Configuration](#-configuration)

</div>

---

## 📌 Overview

This platform is a **Spring Boot microservice** that turns raw text documents into a queryable knowledge base and routes every incoming question to the right answering strategy automatically:

- **Smart Intent Routing** — a lightweight classifier decides whether a query needs document-grounded retrieval (**RAG_QUERY**) or can go straight to the LLM (**DIRECT_LLM**), combining rule-based pattern/keyword matching with a semantic similarity fallback.
- **Local, Free Embeddings** — document chunks are embedded on-device with `all-MiniLM-L6-v2` (ONNX runtime via Spring AI Transformers) — no embedding API key required.
- **In-Memory Vector Store** — Spring AI's `SimpleVectorStore` powers similarity search over ingested chunks.
- **Pluggable LLM Backend** — chat completions are routed through Spring AI's OpenAI-compatible client, pointed at **Groq's** free-tier Llama 3 endpoint by default.
- **Resilience Built In** — every LLM call is wrapped with a Resilience4j circuit breaker + retry policy and a graceful fallback response.
- **Event-Driven Pipeline** — Kafka topics decouple document ingestion and query analytics from the request/response path.
- **JWT-Secured API** — Spring Security + stateless JWT auth protects the platform, with public endpoints carved out for the chat/query/demo surface.
- **Conversation Memory** — chat turns are persisted to MySQL and retrievable per `conversationId`.
- **Built-in Web UI** — a self-contained dashboard (`static/index.html`) is served directly by the Spring Boot app for quick manual testing.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎯 **Intent Classification** | Regex + keyword rules for general-knowledge queries, semantic-search fallback (cosine floor `0.35`) for document-grounded ones |
| 📚 **Document Ingestion** | Token-based chunking (`TokenTextSplitter`, chunk size 60) with source-ID tagging for traceability |
| 🔎 **Vector Retrieval** | In-memory `SimpleVectorStore` similarity search, top-K context assembly for grounded prompts |
| 🤖 **LLM Routing** | Spring AI `ChatClient` / `OpenAiChatModel` against a Groq-hosted Llama 3 model (OpenAI-compatible API) |
| 🛡️ **Resilience** | `@CircuitBreaker` + `@Retry` (Resilience4j) around every LLM call, with a friendly fallback message |
| ⚡ **Async Event Pipeline** | Kafka topics `document.ingested` and `query.processed` for decoupled ingestion and analytics |
| 🔐 **JWT Authentication** | Register/login endpoints issue signed JWTs; `JwtAuthFilter` enforces auth on protected routes |
| 💾 **Conversation History** | Every query + answer pair persisted to MySQL (`chat_messages`) via Spring Data JPA |
| 🌐 **REST API** | Clean JSON endpoints for querying, ingesting, retrieval testing, and auth |
| 🖥️ **Embedded Web UI** | Tabbed HTML/CSS/JS dashboard shipped in `src/main/resources/static` |
| ⚙️ **CORS Configured** | Explicit allowed origins for local frontend development (`3000`, `4200`, `8080`, etc.) |

---

## 🏗️ Architecture

```
                          ┌─────────────────────────┐
                          │   Client / Web UI        │
                          │  (static/index.html)     │
                          └────────────┬─────────────┘
                                       │  REST (JWT-protected)
                                       ▼
                          ┌─────────────────────────┐
                          │      QueryController      │
                          │        /api/query         │
                          └────────────┬─────────────┘
                                       │
                                       ▼
                     ┌─────────────────────────────────┐
                     │   IntentClassificationService     │
                     │  Pattern/keyword rules  ──►  or   │
                     │  Semantic search (score ≥ 0.35)   │
                     └───────┬───────────────┬──────────┘
                     RAG_QUERY│               │DIRECT_LLM
                              ▼               │
                 ┌─────────────────────┐      │
                 │ DocumentIngestion    │      │
                 │ Service (retrieval)  │      │
                 │  SimpleVectorStore   │      │
                 │  (MiniLM embeddings) │      │
                 └──────────┬───────────┘      │
                            │ context           │
                            ▼                   ▼
                    ┌───────────────────────────────┐
                    │        LlmRouterService         │
                    │  Spring AI OpenAiChatModel       │
                    │  (Groq · Llama 3) + Resilience4j │
                    │  circuit breaker / retry /       │
                    │  fallback response                │
                    └────────────────┬─────────────────┘
                                     │
                     ┌───────────────┼────────────────┐
                     ▼                                 ▼
        ┌─────────────────────┐           ┌─────────────────────────┐
        │  ChatHistoryService   │           │   QueryEventProducer     │
        │  → MySQL (JPA)         │           │   → Kafka "query.processed"│
        └─────────────────────┘           └─────────────────────────┘

  Document Ingestion (async path)
  ┌─────────────────┐   Kafka "document.ingested"   ┌───────────────────────┐
  │ IngestionController │ ─────────────────────────► │ DocumentEventConsumer  │
  │   /api/ingest        │                            │  → chunk + embed +     │
  └─────────────────┘                                │    store in vector DB  │
                                                       └───────────────────────┘
```

---

## ⚡ Quick Start

### Prerequisites

- Java 21+
- Maven (or use the bundled `./mvnw`)
- MySQL running locally
- Kafka + Zookeeper (via the provided `docker-compose.yml`)
- A free [Groq](https://console.groq.com/) API key (OpenAI-compatible endpoint)

### 1. Clone the repository

```bash
git clone https://github.com/Tamilselvan-19/AI-Powered-RAG-Microservices-Platform.git
cd AI-Powered-RAG-Microservices-Platform
```

### 2. Start Kafka + Zookeeper

```bash
docker-compose up -d
```

### 3. Configure `src/main/resources/application.properties`

```properties
spring.datasource.url=jdbc:mysql://localhost:3306/ai_microservices
spring.datasource.username=root
spring.datasource.password=your_mysql_password

spring.ai.openai.api-key=your_groq_api_key
spring.ai.openai.base-url=https://api.groq.com/openai/v1
spring.ai.openai.chat.options.model=llama3-8b-8192

app.jwt.secret=your_random_string_at_least_32_characters_long
app.jwt.expiration-ms=86400000

spring.kafka.bootstrap-servers=localhost:9092
spring.kafka.consumer.group-id=ai-microservices-group
```

> 💡 Create the MySQL schema (`ai_microservices`) beforehand — JPA will create the `users` and `chat_messages` tables automatically via `ddl-auto`.

### 4. Build and run

```bash
./mvnw spring-boot:run
```

> ⚠️ On first run, Spring AI Transformers downloads the local `all-MiniLM-L6-v2` embedding model (~90MB) — expect a short one-time delay.

### 5. Open the app

Visit **[http://localhost:8080](http://localhost:8080)** for the built-in chat/ingestion dashboard.

---

## 🌐 API Reference

All endpoints return JSON unless noted otherwise. Most routes are public for demo purposes; auth endpoints issue JWTs for protected use cases.

### `POST /api/auth/register`

Register a new user and receive a JWT.

```bash
curl -X POST http://localhost:8080/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"Passw0rd123"}'
```

### `POST /api/auth/login`

Authenticate and receive a JWT.

```bash
curl -X POST http://localhost:8080/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"alice","password":"Passw0rd123"}'
```

### `POST /api/query`

Main entry point — classifies intent, retrieves context if needed, calls the LLM, persists the turn, and emits a Kafka analytics event.

```bash
curl -X POST http://localhost:8080/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is our refund policy?","conversationId":"conv-1"}'
```

**Response:**
```json
{
  "answer": "Refunds are issued within 14 days of purchase...",
  "intentUsed": "RAG_QUERY",
  "providerUsed": "groq",
  "fallbackTriggered": false,
  "conversationId": "conv-1"
}
```

### `GET /api/query/history/{conversationId}`

Returns the full chat history for a conversation, ordered by timestamp.

### `GET /api/query/test-retrieval?query=...`

Returns raw retrieved context for a query, bypassing the LLM — useful for debugging retrieval quality.

### `POST /api/ingest`

Synchronously chunk, embed, and store a document in the vector store.

```bash
curl -X POST http://localhost:8080/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"content":"Our refund policy allows returns within 14 days...", "sourceId":"refund-policy.txt"}'
```

### `POST /api/chat`

Simplified single-shot chat endpoint (RAG-aware) used by the built-in web dashboard.

### `GET /api/test/classify?query=...`

Debug endpoint exposing the raw intent classification result (`RAG_QUERY` / `DIRECT_LLM`).

### `GET /api/ping` · `GET /actuator/health`

Liveness checks.

---

## ⛓️ Event-Driven Ingestion (Kafka)

Documents can also be ingested **asynchronously**: publishing a `DocumentIngestedEvent` to the `document.ingested` topic triggers `DocumentEventConsumer`, which chunks, embeds, and stores the content without blocking the caller. Every processed query likewise emits a `QueryProcessedEvent` on `query.processed`, giving you a stream to hook analytics, logging, or downstream services into — independent of the synchronous request/response path.

---

## 📁 Project Structure

```
AI-Powered-RAG-Microservices-Platform/
├── src/main/java/com/example/AI_microservices/
│   ├── config/          # Security, JWT, CORS, Kafka, vector store & embedding beans
│   ├── controller/      # REST controllers (auth, chat, query, ingestion)
│   ├── event/           # Kafka event records
│   ├── exception/       # Global exception handling
│   ├── model/           # JPA entities + request/response records
│   ├── repository/      # Spring Data JPA repositories
│   └── service/         # Intent classification, ingestion, LLM routing, Kafka producers/consumers
├── src/main/resources/
│   ├── application.properties
│   └── static/index.html   # Built-in chat/ingestion dashboard
├── docker-compose.yml   # Kafka + Zookeeper for local dev
├── pom.xml
└── mvnw / mvnw.cmd
```

---

## ⚙️ Configuration

Key properties (`src/main/resources/application.properties`):

| Property | Purpose |
|---|---|
| `spring.datasource.*` | MySQL connection for users + chat history |
| `spring.ai.openai.api-key` | LLM provider key (Groq, OpenAI-compatible) |
| `spring.ai.openai.base-url` | Set to Groq's endpoint by default (`api.groq.com/openai/v1`) |
| `spring.ai.openai.chat.options.model` | Chat model, e.g. `llama3-8b-8192` |
| `app.jwt.secret` / `app.jwt.expiration-ms` | JWT signing key and token lifetime |
| `spring.kafka.bootstrap-servers` | Kafka broker address |
| `spring.data.redis.host` / `port` | Reserved for intent-classification caching |
| `ALLOWED_ORIGINS` | CORS allow-list for frontend origins |

> 🔑 Because the LLM client is Spring AI's OpenAI integration pointed at a custom `base-url`, swapping providers (OpenAI, Groq, or any OpenAI-compatible host) is a one-line config change.

---

## 🧪 Testing

```bash
./mvnw test
```

---

## ⚠️ Disclaimer

> This project is intended for **educational and demonstration purposes**. Default credentials, in-memory vector storage, and permissive CORS/public-endpoint settings are suited for local development — review and harden security, secrets management, and persistence choices before any production use.

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push and open a Pull Request

---

## 👤 Author

**Tamilselvan** — [@Tamilselvan-19](https://github.com/Tamilselvan-19)

---

<div align="center">
  <sub>Built with ❤️ using Spring Boot · Spring AI · Kafka · MySQL · Groq</sub>
</div>
