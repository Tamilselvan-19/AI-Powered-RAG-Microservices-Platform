package com.example.AI_microservices.controller;

import com.example.AI_microservices.service.DocumentIngestionService;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@RequestMapping("/api")
public class IngestionController {

    private final DocumentIngestionService documentIngestionService;

    public IngestionController(DocumentIngestionService documentIngestionService) {
        this.documentIngestionService = documentIngestionService;
    }

    @PostMapping("/ingest")
    public ResponseEntity<Map<String, Object>> ingest(@RequestBody IngestRequest request) {
        // SYNCHRONOUS - store chunks immediately
        int chunks = documentIngestionService.ingest(request.content(), request.sourceId());

        return ResponseEntity.ok(Map.of(
                "sourceId", request.sourceId(),
                "chunksCreated", chunks,
                "status", "ingested"
        ));
    }

    public record IngestRequest(String content, String sourceId) {}
}