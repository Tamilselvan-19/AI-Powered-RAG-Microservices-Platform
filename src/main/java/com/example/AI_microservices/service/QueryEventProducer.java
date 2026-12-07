package com.example.AI_microservices.service;

import com.example.AI_microservices.event.QueryProcessedEvent;
import org.springframework.kafka.core.KafkaTemplate;
import org.springframework.stereotype.Service;

@Service
public class QueryEventProducer {

    private static final String TOPIC = "query.processed";

    private final KafkaTemplate<String, QueryProcessedEvent> kafkaTemplate;

    public QueryEventProducer(KafkaTemplate<String, QueryProcessedEvent> kafkaTemplate) {
        this.kafkaTemplate = kafkaTemplate;
    }

    public void publishQueryResult(QueryProcessedEvent event) {
        kafkaTemplate.send(TOPIC, event.conversationId(), event)
                .whenComplete((result, ex) -> {
                    if (ex == null) {
                        System.out.println("✅ Sent event to Kafka: " + event.conversationId());
                    } else {
                        System.err.println("❌ Failed to send event: " + ex.getMessage());
                    }
                });
    }
}