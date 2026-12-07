package com.example.AI_microservices.event;

public record DocumentIngestedEvent(
        String sourceId,
        String content,
        long timestamp
) {}