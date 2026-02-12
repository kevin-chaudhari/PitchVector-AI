"""
Cricket Commentary RAG Pipeline
Main class for retrieval-augmented commentary generation
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import sys

# Add current directory to path
sys.path.append(str(Path(__file__).parent))
from prompt_templates import create_context_text, build_rag_prompt, build_simple_prompt


class CricketCommentaryRAG:
    """RAG system for generating cricket commentary"""
    
    def __init__(self, data_path: str = "/Users/vrajchaudhari/Desktop/Commentary"):
        self.data_path = Path(data_path)
        self.embedder = None
        self.index = None
        self.train_data = None
        self.context_texts = None
        self.llm = None
        
    def load_embedder(self, model_name='sentence-transformers/all-mpnet-base-v2'):
        """Load sentence transformer model"""
        from sentence_transformers import SentenceTransformer
        
        print(f"Loading embedding model: {model_name}...")
        self.embedder = SentenceTransformer(model_name)
        print(f"✓ Model loaded\n")
    
    def load_index(self):
        """Load FAISS index and training data"""
        
        # Load FAISS index
        try:
            import faiss
            index_path = self.data_path / "commentary_embeddings.index"
            
            if not index_path.exists():
                print(f"WARNING: FAISS index not found at {index_path}")
                print("Run build_embeddings.py first to create the index.\n")
                return False
            
            print(f"Loading FAISS index from {index_path}...")
            self.index = faiss.read_index(str(index_path))
            print(f"✓ Loaded index with {self.index.ntotal:,} vectors\n")
            
        except ImportError:
            print("WARNING: faiss not installed. Install with:")
            print("  python3 -m pip install faiss-cpu\n")
            print("Continuing without retrieval (direct generation only)...\n")
            return False
        
        # Load training data
        train_path = self.data_path / "train_data.json"
        if not train_path.exists():
            train_path = self.data_path / "train_sample.json"
        
        print(f"Loading training data from {train_path}...")
        with open(train_path, 'r') as f:
            self.train_data = json.load(f)
        print(f"✓ Loaded {len(self.train_data):,} training records\n")
        
        # Load context texts
        context_path = self.data_path / "context_texts.json"
        if context_path.exists():
            print(f"Loading context texts...")
            with open(context_path, 'r') as f:
                self.context_texts = json.load(f)
            print(f"✓ Loaded {len(self.context_texts):,} context texts\n")
        
        return True
    
    def setup_llm(self, api_key:Optional[str] = None, model="gpt-3.5-turbo"):
        """Setup LLM for generation"""
        
        if api_key:
            from openai import OpenAI
            self.llm = OpenAI(api_key=api_key)
            self.llm_model = model
            print(f"✓ OpenAI LLM setup ({model})\n")
        else:
            print("WARNING: No API key provided. LLM not initialized.")
            print("To use OpenAI, call: rag.setup_llm(api_key='your-key')\n")
    
    def retrieve(self, ball_record: Dict, k: int = 5) -> List[Dict]:
        """Retrieve similar situations from training data"""
        
        if self.index is None or self.train_data is None:
            print("WARNING: Index not loaded. Skipping retrieval.")
            return []
        
        # Create query text
        query_text = create_context_text(ball_record)
        
        # Embed query
        query_emb = self.embedder.encode([query_text], convert_to_numpy=True)
        
        # Normalize for cosine similarity
        import faiss
        faiss.normalize_L2(query_emb)
        
        # Search
        distances, indices = self.index.search(query_emb, k)
        
        # Get retrieved records
        retrieved = []
        for dist, idx in zip(distances[0], indices[0]):
            record = self.train_data[idx].copy()
            record['_similarity_score'] = float(dist)
            retrieved.append(record)
        
        return retrieved
    
    def generate_with_llm(self, prompt: str) -> str:
        """Generate commentary using LLM"""
        
        if self.llm is None:
            return "[LLM not initialized - provide API key]"
        
        try:
            response = self.llm.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "You are an expert cricket commentator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,
                max_tokens=100
            )
            
            commentary = response.choices[0].message.content.strip()
            return commentary
            
        except Exception as e:
            return f"[Error: {str(e)}]"
    
    def generate_commentary(
        self, 
        ball_record: Dict, 
        use_retrieval: bool = True,
        k: int = 5
    ) -> Dict:
        """Generate commentary for a ball"""
        
        result = {
            'ball_record': ball_record,
            'retrieved': [],
            'prompt': '',
            'generated_commentary': '',
            'ground_truth': ball_record.get('output', {}).get('commentary', '')
        }
        
        # Retrieve similar situations
        if use_retrieval and self.index is not None:
            retrieved = self.retrieve(ball_record, k=k)
            result['retrieved'] = retrieved
            prompt = build_rag_prompt(ball_record, retrieved)
        else:
            prompt = build_simple_prompt(ball_record)
        
        result['prompt'] = prompt
        
        # Generate commentary
        if self.llm is not None:
            result['generated_commentary'] = self.generate_with_llm(prompt)
        else:
            result['generated_commentary'] = "[Set up LLM to generate]"
        
        return result
    
    def generate_batch(
        self,
        ball_records: List[Dict],
        use_retrieval: bool = True,
        k: int = 5,
        verbose: bool = False
    ) -> List[Dict]:
        """Generate commentary for multiple balls"""
        
        from tqdm import tqdm
        
        results = []
        iterator = tqdm(ball_records, desc="Generating") if verbose else ball_records
        
        for record in iterator:
            result = self.generate_commentary(record, use_retrieval=use_retrieval, k=k)
            results.append(result)
        
        return results


def demo():
    """Demo the RAG pipeline"""
    
    print("\n" + "=" * 60)
    print("CRICKET COMMENTARY RAG DEMO")
    print("=" * 60 + "\n")
    
    # Initialize RAG
    rag = CricketCommentaryRAG()
    
    # Load components
    rag.load_embedder()
    index_loaded = rag.load_index()
    
    # Note about LLM
    print("=" * 60)
    print("LLM SETUP")
    print("=" * 60)
    print("To generate commentary, you need an OpenAI API key.")
    print("Set environment variable: export OPENAI_API_KEY='your-key'")
    print("Or call: rag.setup_llm(api_key='your-key')\n")
    
    import os
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        rag.setup_llm(api_key=api_key)
    
    # Load test data
    test_path = Path("/Users/vrajchaudhari/Desktop/Commentary/test_sample.json")
    if not test_path.exists():
        test_path = Path("/Users/vrajchaudhari/Desktop/Commentary/val_sample.json")
    
    print(f"Loading test data from {test_path}...")
    with open(test_path, 'r') as f:
        test_data = json.load(f)
    print(f"✓ Loaded {len(test_data)} test records\n")
    
    # Test on a few examples
    print("=" * 60)
    print("TESTING COMMENTARY GENERATION")
    print("=" * 60 + "\n")
    
    for i, test_ball in enumerate(test_data[:3], 1):
        print(f"Example {i}:")
        print(f"  Match: {test_ball['match_context']['format']}")
        print(f"  Bowler: {test_ball['bowler']['name']}")
        print(f"  Batsman: {test_ball['batsman']['name']}")
        print(f"  Outcome: {test_ball['delivery']['outcome']} - {test_ball['delivery']['runs']} runs")
        
        result = rag.generate_commentary(test_ball, use_retrieval=index_loaded, k=3)
        
        if result['retrieved']:
            print(f"\n  Retrieved {len(result['retrieved'])} similar situations")
        
        print(f"\n  Ground Truth:")
        print(f"    \"{result['ground_truth']}\"")
        
        print(f"\n  Generated:")
        print(f"    \"{result['generated_commentary']}\"")
        
        print("\n" + "-" * 60 + "\n")
    
    print("=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print("\nTo generate more commentary:")
    print("  python3 generate_commentary.py --input test_sample.json --output results.json")


if __name__ == "__main__":
    demo()
