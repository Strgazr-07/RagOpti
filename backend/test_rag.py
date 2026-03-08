"""Test script to verify RAG pipeline functionality"""
import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

async def test_pipeline():
    from app.services.document_processor import DocumentProcessor
    from app.services.embeddings import EmbeddingService
    from app.services.vector_store import VectorStore
    from app.services.llm_service import LLMService
    from dataclasses import asdict
    
    print("=" * 60)
    print("RAG Pipeline Test")
    print("=" * 60)
    
    # Read test document
    with open('../test_document.txt', 'r') as f:
        content = f.read()
    
    print(f'\n1. Document loaded: {len(content)} characters')
    
    # Process document
    processor = DocumentProcessor()
    doc_info = await processor.process_document(
        content=content.encode(),
        filename='test_document.txt',
        session_id='test_session'
    )
    print(f'2. Processed document: {doc_info["char_count"]} chars')
    
    # Chunk the document
    chunks = processor.chunk_text(
        text=doc_info['content'],
        chunk_size=800,
        chunk_overlap=100,
        doc_id=doc_info['doc_id']
    )
    print(f'3. Created {len(chunks)} chunks')
    
    # Test embedding (just first 2 chunks to save API calls)
    print(f'\n4. Testing embeddings (first 2 chunks)...')
    embedding_service = EmbeddingService()
    test_texts = [c.content for c in chunks[:2]]
    embeddings = await embedding_service.embed_texts(test_texts)
    print(f'   Generated {len(embeddings)} embeddings, dimension: {len(embeddings[0])}')
    
    # Store in vector store
    print(f'\n5. Storing in vector store...')
    vector_store = VectorStore()
    await vector_store.add_vectors(
        store_key='test_store',
        vectors=embeddings,
        documents=[asdict(c) for c in chunks[:2]]
    )
    stats = await vector_store.get_store_stats('test_store')
    print(f'   Stored {stats["num_vectors"]} vectors')
    
    # Test query
    print(f'\n6. Testing query...')
    query = "What are the key features of the RAG Pipeline Optimizer?"
    query_embedding = await embedding_service.embed_query(query)
    print(f'   Query embedded, dimension: {len(query_embedding)}')
    
    # Search
    results = await vector_store.search(
        store_key='test_store',
        query_vector=query_embedding,
        top_k=2
    )
    print(f'   Found {len(results)} relevant chunks:')
    for i, r in enumerate(results):
        print(f'   - Score: {r["score"]:.3f}, Content: "{r["content"][:60]}..."')
    
    # Test LLM
    print(f'\n7. Testing LLM response generation...')
    llm = LLMService()
    context = "\n".join([r["content"] for r in results])
    response, tokens = await llm.generate_response(query=query, context=context)
    print(f'   Response ({tokens} tokens):')
    print(f'   "{response[:200]}..."')
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(test_pipeline())
