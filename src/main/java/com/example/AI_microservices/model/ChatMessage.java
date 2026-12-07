package com.example.AI_microservices.model;

import jakarta.persistence.*;
import java.time.LocalDateTime;

@Entity
@Table(name = "chat_messages")
public class ChatMessage {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "conversation_id", nullable = false, length = 255)
    private String conversationId;

    @Column(name = "query_text", nullable = false, columnDefinition = "TEXT")
    private String queryText;

    @Column(name = "response_text", nullable = false, columnDefinition = "TEXT")
    private String responseText;

    @Column(name = "intent_used", length = 50)
    private String intentUsed;

    @Column(name = "provider_used", length = 50)
    private String providerUsed;

    @Column(name = "timestamp", nullable = false)
    private LocalDateTime timestamp;

    public ChatMessage() {}

    public ChatMessage(String conversationId, String queryText, String responseText,
                       String intentUsed, String providerUsed) {
        this.conversationId = conversationId;
        this.queryText = queryText;
        this.responseText = responseText;
        this.intentUsed = intentUsed;
        this.providerUsed = providerUsed;
        this.timestamp = LocalDateTime.now();
    }

    // Getters
    public Long getId() { return id; }
    public String getConversationId() { return conversationId; }
    public String getQueryText() { return queryText; }
    public String getResponseText() { return responseText; }
    public String getIntentUsed() { return intentUsed; }
    public String getProviderUsed() { return providerUsed; }
    public LocalDateTime getTimestamp() { return timestamp; }

    // Setters
    public void setId(Long id) { this.id = id; }
    public void setConversationId(String conversationId) { this.conversationId = conversationId; }
    public void setQueryText(String queryText) { this.queryText = queryText; }
    public void setResponseText(String responseText) { this.responseText = responseText; }
    public void setIntentUsed(String intentUsed) { this.intentUsed = intentUsed; }
    public void setProviderUsed(String providerUsed) { this.providerUsed = providerUsed; }
    public void setTimestamp(LocalDateTime timestamp) { this.timestamp = timestamp; }
}