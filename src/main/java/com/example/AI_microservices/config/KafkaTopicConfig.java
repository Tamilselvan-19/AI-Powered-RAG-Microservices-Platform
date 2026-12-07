package com.example.AI_microservices.config;

import org.apache.kafka.clients.admin.NewTopic;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class KafkaTopicConfig {

    @Bean
    public NewTopic queryProcessedTopic() {
        return new NewTopic("query.processed", 1, (short) 1);
    }

    @Bean
    public NewTopic documentIngestedTopic() {
        return new NewTopic("document.ingested", 1, (short) 1);
    }
}