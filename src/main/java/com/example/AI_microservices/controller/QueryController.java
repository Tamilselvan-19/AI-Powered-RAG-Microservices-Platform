package com.example.AI_microservices.controller;

import com.example.AI_microservices.event.QueryProcessedEvent;
import com.example.AI_microservices.model.ChatMessage;
import com.example.AI_microservices.model.Intent;
import com.example.AI_microservices.model.LlmResponse;
import com.example.AI_microservices.model.QueryRequest;
import com.example.AI_microservices.model.QueryResponse;
import com.example.AI_microservices.service.ChatHistoryService;
import com.example.AI_microservices.service.DocumentIngestionService;
import com.example.AI_microservices.service.IntentClassificationService;
import com.example.AI_microservices.service.LlmRouterService;
import com.example.AI_microservices.service.QueryEventProducer;
import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/api/query")
public class QueryController {

    private final IntentClassificationService intentClassificationService;
    private final LlmRouterService llmRouterService;
    private final DocumentIngestionService documentIngestionService;
    private final QueryEventProducer queryEventProducer;
    private final ChatHistoryService chatHistoryService;

    public QueryController(IntentClassificationService intentClassificationService,
                           LlmRouterService llmRouterService,
                           DocumentIngestionService documentIngestionService,
                           QueryEventProducer queryEventProducer,
                           ChatHistoryService chatHistoryService) {
        this.intentClassificationService = intentClassificationService;
        this.llmRouterService = llmRouterService;
        this.documentIngestionService = documentIngestionService;
        this.queryEventProducer = queryEventProducer;
        this.chatHistoryService = chatHistoryService;
    }

    @GetMapping("/test-retrieval")
    public String testRetrieval(@RequestParam String query) {
        String context = documentIngestionService.findRelevantContext(query);
        return context != null ? context : "NO CONTEXT FOUND";
    }

    @PostMapping
    public QueryResponse handleQuery(@Valid @RequestBody QueryRequest request) {
        System.out.println("\n" + "=".repeat(60));
        System.out.println("📥 QUERY: " + request.query());
        System.out.println("=".repeat(60));

        Intent intent = intentClassificationService.classify(request.query());
        System.out.println("🎯 INTENT: " + intent);

        // Only this part changes inside handleQuery():


        String promptText;
        if (intent == Intent.RAG_QUERY) {
            String context = documentIngestionService.findRelevantContext(request.query());
            if (context == null || context.isBlank()) {
                promptText = request.query();
                intent = Intent.DIRECT_LLM;
            } else {
                promptText = """
            You are a technical support assistant. Use ONLY the provided context to answer.
            Be specific and quote exact numbers/facts. If the answer isn't in the context, say "I don't know."
            
            CONTEXT:
            %s
            
            QUESTION: %s
            """.formatted(context, request.query());
            }
        } else {
            promptText = request.query();
        }

        LlmResponse llmResponse = llmRouterService.generate(promptText);
        System.out.println("🤖 ANSWER: " + llmResponse.text());

        try {
            ChatMessage saved = chatHistoryService.saveMessage(
                    request.conversationId(),
                    request.query(),
                    llmResponse.text(),
                    intent.name(),
                    llmResponse.providerUsed()
            );
            System.out.println("✅ SAVED! ID=" + saved.getId());
        } catch (Exception e) {
            System.err.println("❌ SAVE FAILED: " + e.getMessage());
        }

        QueryProcessedEvent event = new QueryProcessedEvent(
                request.conversationId(),
                request.query(),
                intent.name(),
                llmResponse.text(),
                llmResponse.providerUsed(),
                System.currentTimeMillis()
        );
        queryEventProducer.publishQueryResult(event);
        System.out.println("📤 KAFKA EVENT PUBLISHED");
        System.out.println("=".repeat(60) + "\n");

        return new QueryResponse(
                llmResponse.text(),
                intent,
                llmResponse.providerUsed(),
                llmResponse.fallbackTriggered(),
                request.conversationId()
        );
    }

    @GetMapping("/history/{conversationId}")
    public List<ChatMessage> getChatHistory(@PathVariable String conversationId) {
        return chatHistoryService.getConversationHistory(conversationId);
    }
}