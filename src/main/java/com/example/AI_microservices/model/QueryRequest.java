package com.example.AI_microservices.model;

import jakarta.validation.constraints.NotBlank;

public record QueryRequest(
        @NotBlank(message = "query must not be blank")
        String query,
        String conversationId // optional, client can group turns into a conversation
) {}