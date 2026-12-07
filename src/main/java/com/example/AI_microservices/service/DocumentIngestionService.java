package com.example.AI_microservices.service;

import org.springframework.ai.document.Document;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Service
public class DocumentIngestionService {

    private final VectorStore vectorStore;

    // Smaller chunks = each embedding represents one focused idea rather than
    // several facts blended together. This is what generalizes across
    // arbitrary paragraphs, since you can't predict in advance which sentence
    // a user's question will be phrased closest to.
    private final TokenTextSplitter splitter = TokenTextSplitter.builder()
            .withChunkSize(60)
            .withMinChunkSizeChars(80)
            .withMinChunkLengthToEmbed(5)
            .withMaxNumChunks(10000)
            .withKeepSeparator(true)
            .build();

    public DocumentIngestionService(VectorStore vectorStore) {
        this.vectorStore = vectorStore;
    }

    public int ingest(String content, String sourceId) {
        Document rawDoc = new Document(content, Map.of("sourceId", sourceId));
        List<Document> chunks = splitter.apply(List.of(rawDoc));
        vectorStore.add(chunks);
        System.out.println("✅ Embedded and stored " + chunks.size() + " chunks for: " + sourceId);
        return chunks.size();
    }

    public List<Document> search(String query, int topK) {
        SearchRequest request = SearchRequest.builder()
                .query(query)
                .topK(topK)
                .similarityThreshold(0.0)
                .build();
        return vectorStore.similaritySearch(request);
    }

    // Pull context from more chunks so multi-fact answers (e.g. "compare X and Y")
    // aren't limited to a single chunk's content.
    public String findRelevantContext(String query) {
        List<Document> results = search(query, 5);
        if (results.isEmpty()) return null;

        return results.stream()
                .map(Document::getText)
                .collect(Collectors.joining("\n\n"));
    }
}