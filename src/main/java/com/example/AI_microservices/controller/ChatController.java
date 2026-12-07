package com.example.AI_microservices.controller;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.Map;
import java.util.stream.Collectors;

@RestController
@RequestMapping("/api")
public class ChatController {

    private final ChatClient chatClient;
    private final VectorStore vectorStore;

    public ChatController(ChatClient.Builder chatClientBuilder, VectorStore vectorStore) {
        this.chatClient = chatClientBuilder.build();
        this.vectorStore = vectorStore;
    }

    @PostMapping("/chat")
    public ResponseEntity<Map<String, Object>> chat(@RequestBody Map<String, String> request) {
        String message = request.get("message");

        if (message == null || message.trim().isEmpty()) {
            Map<String, Object> error = new HashMap<>();
            error.put("error", "Message cannot be empty");
            return ResponseEntity.badRequest().body(error);
        }

        try {
            String context = "";
            boolean ragUsed = false;

            // Try RAG if vector store is available
            if (vectorStore != null) {
                try {
                    // Use simple search query
                    var results = vectorStore.similaritySearch(message);

                    if (results != null && !results.isEmpty()) {
                        context = results.stream()
                                .map(doc -> doc.getText())
                                .collect(Collectors.joining("\n\n"));
                        ragUsed = true;
                    }
                } catch (Exception e) {
                    System.out.println("Vector search error: " + e.getMessage());
                }
            }

            // Build prompt
            String promptText;
            if (!context.isEmpty()) {
                promptText = "Based ONLY on the following context, answer the question. If the answer is not in the context, say 'I don't have that information in my knowledge base.'\n\n" +
                        "Context:\n" + context + "\n\n" +
                        "Question: " + message;
            } else {
                promptText = message;
            }

            // Call AI
            String response = chatClient.prompt()
                    .user(promptText)
                    .call()
                    .content();

            Map<String, Object> result = new HashMap<>();
            result.put("response", response);
            result.put("intent", ragUsed ? "RAG_QUERY" : "GENERAL_QUERY");
            result.put("provider", "openai");

            return ResponseEntity.ok(result);

        } catch (Exception e) {
            Map<String, Object> error = new HashMap<>();
            error.put("response", "Sorry, I encountered an error: " + e.getMessage());
            error.put("intent", "ERROR");
            error.put("provider", "system");
            return ResponseEntity.ok(error);
        }
    }
}