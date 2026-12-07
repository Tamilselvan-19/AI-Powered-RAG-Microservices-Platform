package com.example.AI_microservices.service;

import com.example.AI_microservices.model.Intent;
import org.springframework.ai.document.Document;
import org.springframework.stereotype.Service;

import java.util.*;
import java.util.regex.Pattern;

@Service
public class IntentClassificationService {

    // Low floor, not a "confidence" cutoff. Its only job is to reject
    // obviously unrelated matches (near-zero similarity). The LLM's own
    // "answer only from context, else say I don't know" instruction
    // handles the real relevance judgment — that generalizes across
    // documents far better than a hand-tuned cosine threshold does.
    private static final double RAG_FLOOR = 0.35; // raised from 0.15 based on production false-positive data

    private final DocumentIngestionService documentIngestionService;

    public IntentClassificationService(DocumentIngestionService documentIngestionService) {
        this.documentIngestionService = documentIngestionService;
    }

    private static final List<Pattern> GENERAL_PATTERNS = Arrays.asList(
            Pattern.compile("^who\\s+(is|was|are|were)\\s+(the\\s+)?(current|present|former|past|first|last|next)?\\s*(prime minister|president|king|queen|ruler|leader|minister|mayor|governor|chief|head)"),
            Pattern.compile("^what\\s+(is|was)\\s+(the\\s+)?(capital|population|currency|language|flag|national|largest|smallest|deepest|highest|longest|oldest|newest)"),
            Pattern.compile("^when\\s+(did|was|were)\\s+"),
            Pattern.compile("^where\\s+(is|was|are|were)\\s+"),
            Pattern.compile("^how\\s+(old|tall|big|far|deep|wide)\\s+(is|was|are|were)\\s+"),
            Pattern.compile("^which\\s+(country|city|state|planet|river|mountain|ocean|continent|language|animal|bird|tree|flower)"),
            Pattern.compile("^why\\s+(did|is|was|are|were|do|does|did|can|could|would|should)\\s+"),
            Pattern.compile("^(tell me|give me|share|explain)\\s+(a|an|the|some|any)\\s+"),
            Pattern.compile("^(can you|could you|will you)\\s+(tell|explain|describe|help)"),
            Pattern.compile("^(hi|hello|hey|how are you|how r u|what's up|good morning|good evening)\\b")
    );

    private static final Set<String> GENERAL_WORDS = new HashSet<>(Arrays.asList(
            "prime minister", "president", "king", "queen", "ruler", "leader",
            "capital", "country", "nation", "population", "world", "earth",
            "history", "invented", "discovered", "founded", "born", "died",
            "weather", "climate", "season", "forecast",
            "meaning", "definition", "synonym", "antonym", "translate",
            "language", "speak", "word", "sentence", "paragraph",
            "math", "calculate", "solve", "equation", "formula", "algebra", "geometry",
            "recipe", "cook", "ingredient", "food", "dish", "cuisine",
            "movie", "actor", "actress", "singer", "song", "album", "band", "music",
            "book", "author", "novel", "poem", "poet", "writer",
            "sports", "team", "player", "game", "score", "match", "tournament",
            "news", "current", "today", "yesterday", "tomorrow", "date", "time now",
            "joke", "story", "poem", "quote", "fact", "trivia", "riddle",
            "finance minister", "chief minister", "governor", "mayor",
            "malaysia", "india", "america", "china", "japan", "france", "germany", "usa", "us", "uk", "russia", "brazil", "canada", "australia"
    ));

    public Intent classify(String query) {
        String queryLower = query.toLowerCase().trim();
        if (queryLower.isEmpty()) return Intent.DIRECT_LLM;

        for (Pattern pattern : GENERAL_PATTERNS) {
            if (pattern.matcher(queryLower).find()) {
                System.out.println("🎯 INTENT: DIRECT_LLM (matched general pattern)");
                return Intent.DIRECT_LLM;
            }
        }

        for (String word : GENERAL_WORDS) {
            Pattern wordPattern = Pattern.compile("\\b" + Pattern.quote(word) + "\\b");
            if (wordPattern.matcher(queryLower).find()) {
                System.out.println("🎯 INTENT: DIRECT_LLM (matched general word: " + word + ")");
                return Intent.DIRECT_LLM;
            }
        }

        try {
            // Wider net: check more candidates, not just the single top chunk.
            List<Document> relevantDocs = documentIngestionService.search(query, 5);

            if (!relevantDocs.isEmpty()) {
                Document top = relevantDocs.get(0);
                Double bestScore = top.getScore();
                double score = bestScore != null ? bestScore : 0.0;

                System.out.println("📄 Top match score: " + score + " | preview: "
                        + top.getText().substring(0, Math.min(60, top.getText().length())) + "...");

                if (score >= RAG_FLOOR) {
                    System.out.println("🎯 INTENT: RAG_QUERY (score=" + score + ")");
                    return Intent.RAG_QUERY;
                }
            } else {
                System.out.println("📖 No documents in vector store matched this query");
            }
        } catch (Exception e) {
            System.err.println("⚠️ Semantic search failed during intent classification: " + e.getMessage());
        }

        System.out.println("🎯 INTENT: DIRECT_LLM (no relevant docs found)");
        return Intent.DIRECT_LLM;
    }
}