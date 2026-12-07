package com.example.AI_microservices.config;

import com.knuddels.jtokkit.api.EncodingType;
import org.springframework.ai.document.Document;
import org.springframework.ai.document.MetadataMode;
import org.springframework.ai.embedding.BatchingStrategy;
import org.springframework.ai.embedding.TokenCountBatchingStrategy;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class EmbeddingConfig {

    @Bean
    public BatchingStrategy customBatchingStrategy() {
        return new TokenCountBatchingStrategy(
                EncodingType.CL100K_BASE,
                8000,      // maxInputTokenCount — well above MiniLM's actual ~256 token window
                0.1,       // reservePercentage — 10% safety buffer
                Document.DEFAULT_CONTENT_FORMATTER,
                MetadataMode.NONE
        );
    }
}