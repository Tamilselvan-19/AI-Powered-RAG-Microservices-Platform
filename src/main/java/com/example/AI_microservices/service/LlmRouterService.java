package com.example.AI_microservices.service;

import com.example.AI_microservices.model.LlmResponse;
import io.github.resilience4j.circuitbreaker.annotation.CircuitBreaker;
import io.github.resilience4j.retry.annotation.Retry;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.openai.OpenAiChatModel;
import org.springframework.stereotype.Service;

@Service
public class LlmRouterService {

    private static final Logger log = LoggerFactory.getLogger(LlmRouterService.class);

    private final OpenAiChatModel chatModel;

    public LlmRouterService(OpenAiChatModel chatModel) {
        this.chatModel = chatModel;
    }

    @CircuitBreaker(name = "llmRouter", fallbackMethod = "fallbackGenerate")
    @Retry(name = "llmRouter")
    public LlmResponse generate(String promptText) {
        Prompt prompt = new Prompt(promptText);

        try {
            long startTime = System.currentTimeMillis();
            String result = chatModel.call(prompt)
                    .getResult()
                    .getOutput()
                    .getText();
            long duration = System.currentTimeMillis() - startTime;

            log.info("LLM call completed in {}ms", duration);
            return new LlmResponse(result, "groq", false);

        } catch (Exception e) {
            log.error("LLM call failed: {}", e.getMessage());
            throw new IllegalStateException("LLM provider failed: " + e.getMessage(), e);
        }
    }

    public LlmResponse fallbackGenerate(String promptText, Exception ex) {
        log.warn("Circuit breaker active or retries exhausted. Returning fallback response.");

        String fallbackMessage = """
            I'm sorry, but I'm unable to process your request right now due to a temporary 
            service issue. Please try again in a few moments.
            """.trim();

        return new LlmResponse(fallbackMessage, "fallback", true);
    }
}