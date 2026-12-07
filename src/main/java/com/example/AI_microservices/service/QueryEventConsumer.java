package com.example.AI_microservices.service;

import com.example.AI_microservices.event.QueryProcessedEvent;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.stereotype.Service;

@Service
public class QueryEventConsumer {

    @KafkaListener(topics = "query.processed", groupId = "analytics-group")
    public void handleQueryEvent(QueryProcessedEvent event) {
        System.out.println("📥 Received Kafka Event:");
        System.out.println("  Conversation ID: " + event.conversationId());
        System.out.println("  Query: " + event.query());
        System.out.println("  Intent: " + event.intent());
        System.out.println("  Provider: " + event.providerUsed());
        System.out.println("  Timestamp: " + event.timestamp());
        System.out.println("  Answer preview: " + event.answer().substring(0, Math.min(100, event.answer().length())) + "...");
        System.out.println("--------------------------------------------------");

        // TODO: Save to database, send to analytics dashboard, etc.
    }
}