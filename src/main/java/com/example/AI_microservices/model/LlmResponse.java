package com.example.AI_microservices.model;

public record LlmResponse(
        String text,
        String providerUsed,      // "anthropic" or "openai"
        boolean fallbackTriggered
) {}