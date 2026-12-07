package com.example.AI_microservices.repository;

import com.example.AI_microservices.model.ChatMessage;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import java.util.List;

@Repository
public interface ChatMessageRepository extends JpaRepository<ChatMessage, Long> {

    List<ChatMessage> findByConversationIdOrderByTimestampAsc(String conversationId);

    Page<ChatMessage> findByConversationIdOrderByTimestampAsc(String conversationId, Pageable pageable);
}