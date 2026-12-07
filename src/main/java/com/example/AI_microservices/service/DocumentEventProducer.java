package com.example.AI_microservices.service;

import com.example.AI_microservices.event.DocumentIngestedEvent;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Service;

@Service
public class DocumentEventProducer {

    private static final String TOPIC = "document.ingested";

    private final KafkaTemplate<String, DocumentIngestedEvent> kafkaTemplate;

    public DocumentEventProducer(KafkaTemplate<String, DocumentIngestedEvent> kafkaTemplate) {
        this.kafkaTemplate = kafkaTemplate;
    }

    public void publishDocumentIngested(DocumentIngestedEvent event) {
        kafkaTemplate.send(TOPIC, event.sourceId(), event)
                .whenComplete((result, ex) -> {
                    if (ex == null) {
                        System.out.println("📤 Sent document event to Kafka: " + event.sourceId());
                    } else {
                        System.err.println("❌ Failed to send document event: " + ex.getMessage());
                    }
                });
    }
}