package com.example.AI_microservices.model;

/**
 * The routing decision made by the Intent Classification Service.
 * RAG_QUERY  -> question needs grounding in ingested documents
 * DIRECT_LLM -> general question, no retrieval needed
 */
public enum Intent {
    RAG_QUERY,
    DIRECT_LLM
}