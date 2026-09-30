from retriever import retrieve_for_summary

judgment_id = 23

results = retrieve_for_summary(judgment_id, top_k=8)

for i, result in enumerate(results, 1):
    print(f"\nRank {i}")
    print(f"Chunk Index: {result['chunk_index']}")
    print(f"BM25: {result['bm25_score']:.4f}")
    print(f"Vector: {result['vector_score']:.4f}")
    print(f"RRF: {result['rrf_score']:.5f}")
    print(f"Entity: {result['entity_score']:.2f}")
    print(f"Summary: {result['summary_score']:.2f}")
    print(f"Final: {result['final_score']:.5f}")
    print(f"Content: {result['content'][:500]}")