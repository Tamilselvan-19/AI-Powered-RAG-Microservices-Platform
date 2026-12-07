package com.example.AI_microservices.controller;

import com.example.AI_microservices.model.Intent;
import com.example.AI_microservices.service.IntentClassificationService;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * TEMPORARY test-only controller for Step 4.
 * Lets you verify the classifier works in isolation before wiring it
 * into the real /api/query endpoint later. Safe to delete once the
 * full pipeline is built.
 */
@RestController
public class IntentTestController {

    private final IntentClassificationService intentClassificationService;

    public IntentTestController(IntentClassificationService intentClassificationService) {
        this.intentClassificationService = intentClassificationService;
    }

    @GetMapping("/api/test/classify")
    public Intent testClassify(@RequestParam String query) {
        return intentClassificationService.classify(query);
    }

    @GetMapping("/api/ping")
    public String ping() {
        return "pong";
    }
}