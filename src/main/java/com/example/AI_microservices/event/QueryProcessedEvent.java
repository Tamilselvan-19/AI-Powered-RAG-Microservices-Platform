package com.example.AI_microservices.event;

public record QueryProcessedEvent(
        String conversationId,
        String query,
        String intent,
        String answer,
        String providerUsed,
        long timestamp
) {}