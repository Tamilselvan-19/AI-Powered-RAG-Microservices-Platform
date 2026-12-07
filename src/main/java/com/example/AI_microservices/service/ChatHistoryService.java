
package com.example.AI_microservices.service;

import com.example.AI_microservices.model.ChatMessage;
import com.example.AI_microservices.repository.ChatMessageRepository;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.stereotype.Service;

import java.util.List;

@Service
public class ChatHistoryService {

    private final ChatMessageRepository chatMessageRepository;

    public ChatHistoryService(ChatMessageRepository chatMessageRepository) {
        this.chatMessageRepository = chatMessageRepository;
    }

    public ChatMessage saveMessage(String conversationId, String query, String response,
                                   String intent, String provider) {
        ChatMessage message = new ChatMessage(conversationId, query, response, intent, provider);
        return chatMessageRepository.save(message);
    }

    public List<ChatMessage> getConversationHistory(String conversationId) {
        return chatMessageRepository.findByConversationIdOrderByTimestampAsc(conversationId);
    }

    public Page<ChatMessage> getConversationHistory(String conversationId, Pageable pageable) {
        return null;
    }
}