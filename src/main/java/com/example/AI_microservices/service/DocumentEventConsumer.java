package com.example.AI_microservices.service;

import com.example.AI_microservices.event.DocumentIngestedEvent;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.stereotype.Service;

@Service
public class DocumentEventConsumer {

    private final DocumentIngestionService documentIngestionService;

    public DocumentEventConsumer(DocumentIngestionService documentIngestionService) {
        this.documentIngestionService = documentIngestionService;
    }

    @KafkaListener(topics = "document.ingested", groupId = "document-processing-group")
    public void handleDocumentIngested(DocumentIngestedEvent event) {
        System.out.println("📥 ====================================");
        System.out.println("📥 KAFKA CONSUMER TRIGGERED");
        System.out.println("📥 Processing document async: " + event.sourceId());
        System.out.println("📥 Content length: " + event.content().length());

        try {
            int chunks = documentIngestionService.ingest(event.content(), event.sourceId());
            System.out.println("✅ Document processed: " + event.sourceId() + " → " + chunks + " chunks created");
        } catch (Exception e) {
            System.err.println("❌ FAILED to process document: " + event.sourceId());
            e.printStackTrace();
        }
        System.out.println("📥 ====================================");
    }
}