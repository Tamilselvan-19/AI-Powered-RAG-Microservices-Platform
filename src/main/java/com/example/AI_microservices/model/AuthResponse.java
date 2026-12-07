package com.example.AI_microservices.model;

public record AuthResponse(
        String token,
        String username
) {}