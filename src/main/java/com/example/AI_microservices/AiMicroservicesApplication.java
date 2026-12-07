package com.example.AI_microservices;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.kafka.annotation.EnableKafka;

@SpringBootApplication
public class AiMicroservicesApplication {
	public static void main(String[] args) {
		SpringApplication.run(AiMicroservicesApplication.class, args);
	}
}