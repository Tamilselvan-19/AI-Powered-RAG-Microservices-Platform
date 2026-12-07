package com.example.AI_microservices.model;

public record QueryResponse(
        String answer,
        Intent intentUsed,
        String providerUsed,   // "anthropic" or "openai" - which LLM actually answered
        boolean fallbackTriggered,
        String conversationId
) {}