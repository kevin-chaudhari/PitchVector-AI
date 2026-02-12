"""
Build Embeddings and FAISS Index for RAG Retrieval
"""

import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import sys

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))
from prompt_templates import create_context_text


class EmbeddingBuilder:
    """Build embeddings and FAISS index from training data"""
    
    def __init__(self, data_path: str = "/Users/vrajchaudhari/Desktop/Commentary"):
        self.data_path = Path(data_path)
        self.model = None
        self.train_data = None
        
    def load_model(self, model_name='sentence-transformers/all-mpnet-base-v2'):
        """Load sentence transformer model"""
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print(f"✓ Model loaded (dimension: {self.model.get_sentence_embedding_dimension()})\n")
        
    def load_training_data(self, use_sample=False):
        """Load training data"""
        
        if use_sample:
            filename = "train_sample.json"
            print(f"Loading training sample...")
        else:
            filename = "train_data.json"
            print(f"Loading full training data...")
        
        with open(self.data_path / filename, 'r') as f:
            self.train_data = json.load(f)
        
        print(f"✓ Loaded {len(self.train_data):,} training records\n")
    
    def create_context_texts(self):
        """Create searchable context texts from all training records"""
        
        print("Creating context texts...")
        context_texts = []
        
        for record in tqdm(self.train_data, desc="Processing records"):
            context_text = create_context_text(record)
            context_texts.append(context_text)
        
        print(f"✓ Created {len(context_texts):,} context texts\n")
        return context_texts
    
    def build_embeddings(self, context_texts, batch_size=32):
        """Build embeddings from context texts"""
        
        print(f"Building embeddings (batch size: {batch_size})...")
        print(f"This may take several minutes for large datasets...\n")
        
        # Encode with progress bar
        embeddings = self.model.encode(
            context_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        print(f"\n✓ Built embeddings: shape {embeddings.shape}\n")
        return embeddings
    
    def save_embeddings(self, embeddings, context_texts):
        """Save embeddings and context texts"""
        
        # Save embeddings as numpy array
        emb_path = self.data_path / "embeddings.npy"
        print(f"Saving embeddings to {emb_path}...")
        np.save(emb_path, embeddings)
        print(f"  ✓ Saved embeddings ({embeddings.nbytes / 1024**2:.1f} MB)")
        
        # Save context texts for reference
        context_path = self.data_path / "context_texts.json"
        print(f"Saving context texts to {context_path}...")
        with open(context_path, 'w') as f:
            json.dump(context_texts, f)
        print(f"  ✓ Saved context texts")
        
        print()
    
    def build_faiss_index(self, embeddings):
        """Build FAISS index from embeddings"""
        
        try:
            import faiss
        except ImportError:
            print("ERROR: faiss not installed. Install with:")
            print("  pip install faiss-cpu")
            print("\nSkipping FAISS index creation.")
            return None
        
        print("Building FAISS index...")
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity with normalized vectors)
        
        # Add embeddings
        index.add(embeddings)
        
        print(f"✓ FAISS index built with {index.ntotal:,} vectors\n")
        
        # Save index
        index_path = self.data_path / "commentary_embeddings.index"
        print(f"Saving FAISS index to {index_path}...")
        faiss.write_index(index, str(index_path))
        print(f"  ✓ Saved FAISS index\n")
        
        return index
    
    def test_retrieval(self, index, context_texts, num_tests=3):
        """Test retrieval with sample queries"""
        
        if index is None:
            print("Skipping retrieval test (no FAISS index)")
            return
        
        print(f"{'=' * 60}")
        print("TESTING RETRIEVAL")
        print(f"{'=' * 60}\n")
        
        # Test with random samples
        test_indices = np.random.choice(len(self.train_data), num_tests, replace=False)
        
        for i, test_idx in enumerate(test_indices, 1):
            test_record = self.train_data[test_idx]
            test_text = context_texts[test_idx]
            
            print(f"Test {i}:")
            print(f"Query: {test_text[:200]}...")
            
            # Embed query
            query_emb = self.model.encode([test_text], convert_to_numpy=True)
            import faiss
            faiss.normalize_L2(query_emb)
            
            # Search
            k = 5
            distances, indices = index.search(query_emb, k)
            
            print(f"\nTop {k} matches:")
            for j, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
                result_text = context_texts[idx]
                result_commentary = self.train_data[idx]['output']['commentary']
                print(f"  {j}. Score: {dist:.3f}")
                print(f"     Context: {result_text[:150]}...")
                print(f"     Commentary: \"{result_commentary[:100]}...\"")
            
            print("\n" + "-" * 60 + "\n")


def main():
    """Main execution"""
    
    import argparse
    parser = argparse.ArgumentParser(description='Build embeddings for RAG system')
    parser.add_argument('--sample', action='store_true', help='Use sample data (1K records) for testing')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for encoding')
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("BUILDING RAG EMBEDDINGS")
    print("=" * 60 + "\n")
    
    builder = EmbeddingBuilder()
    
    # Load model
    builder.load_model()
    
    # Load training data
    builder.load_training_data(use_sample=args.sample)
    
    # Create context texts
    context_texts = builder.create_context_texts()
    
    # Build embeddings
    embeddings = builder.build_embeddings(context_texts, batch_size=args.batch_size)
    
    # Save embeddings
    builder.save_embeddings(embeddings, context_texts)
    
    # Build FAISS index
    index = builder.build_faiss_index(embeddings)
    
    # Test retrieval
    if index is not None:
        builder.test_retrieval(index, context_texts, num_tests=3)
    
    print("=" * 60)
    print("EMBEDDING BUILD COMPLETE!")
    print("=" * 60)
    print("\nOutput files:")
    print("  - embeddings.npy (embeddings array)")
    print("  - context_texts.json (searchable texts)")
    print("  - commentary_embeddings.index (FAISS index)")
    print("\nNext: Run rag_pipeline.py to generate commentary")


if __name__ == "__main__":
    main()
