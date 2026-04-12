# RAG Pipeline Test Queries

Upload **rag_test_document.txt** first, then run any of the queries below.
They are grouped by the type of retrieval challenge they present — each
one is designed to exercise the four pipelines differently.

---

## Group 1 — Factual / Keyword-heavy
*(Favour Pipeline B — Hybrid BM25+Dense, because exact terms matter)*

1. What is the CAGR of the global AI market?
2. How much money does JPMorgan Chase save annually using AI fraud detection?
3. What accuracy did DeepMind's AI achieve on diabetic retinopathy detection?
4. How many interactions has Bank of America's Erica assistant handled?
5. What percentage of Amazon's revenue comes from its recommendation engine?

---

## Group 2 — Conceptual / Semantic
*(Favour Pipeline A — Baseline Dense, straightforward semantic match)*

6. How does machine learning differ from traditional software programming?
7. What are the main types of machine learning and when is each used?
8. Why is explainability important for AI systems in business?
9. What is federated learning and why is it used?
10. How do recommendation systems work in e-commerce platforms?

---

## Group 3 — Abstract / Requires Inference
*(Favour Pipeline C — HyDE, because the query phrasing differs from document language)*

11. Can AI help doctors catch diseases earlier than they normally would?
12. Why might a bank prefer AI over traditional credit scoring methods?
13. What makes a company ready to successfully adopt artificial intelligence?
14. How is AI changing the way warehouses and factories operate?
15. What problems can arise when AI is trained on biased historical data?

---

## Group 4 — Multi-faceted / Broad
*(Favour Pipeline D — Multi-query + Reranking, because multiple sub-topics needed)*

16. Summarise all the ways AI is being used in the healthcare sector.
17. What are the risks of deploying AI in business and how can they be mitigated?
18. Compare the build, buy, and fine-tune options for implementing AI in an enterprise.
19. How are large language models being used in finance and legal industries?
20. What does the future of AI look like for business over the next decade?

---

## Bonus — Cross-section Questions
*(Test retrieval across multiple sections simultaneously)*

21. What is RAG, how does it work, and what techniques improve its performance?
22. How does AI benefit both the manufacturing and retail sectors in terms of efficiency?
23. What ethical and regulatory frameworks govern high-risk AI applications?
24. How do companies measure the return on investment from AI projects?
25. What is the difference between supervised, unsupervised, and reinforcement learning?

---

## Quick Single-Query Test
If you just want to verify the system is working end-to-end, use:

> **"What is Retrieval-Augmented Generation and how does it work?"**

This query has a direct, detailed answer in Section 7.2 and exercises
all pipeline strategies — making score differences clearly visible.
