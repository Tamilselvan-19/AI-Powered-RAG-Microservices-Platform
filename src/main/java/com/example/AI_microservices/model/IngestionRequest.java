package com.example.AI_microservices.model;

import jakarta.validation.constraints.NotBlank;

public record IngestionRequest(
        @NotBlank(message = "content must not be blank")
        String content,

        @NotBlank(message = "sourceId must not be blank")
        String sourceId // e.g. "refund-policy.txt" - lets you trace chunks back to their origin
) {}