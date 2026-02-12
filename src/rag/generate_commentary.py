"""
CLI Tool for Generating Cricket Commentary
"""

import json
import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
from rag_pipeline import CricketCommentaryRAG


def main():
    parser = argparse.ArgumentParser(description='Generate cricket commentary using RAG')
    parser.add_argument('--input', type=str, required=True, help='Input JSON file with ball records')
    parser.add_argument('--output', type=str, required=True, help='Output JSON file for results')
    parser.add_argument('--api-key', type=str, help='OpenAI API key (or set OPENAI_API_KEY env var)')
    parser.add_argument('--model', type=str, default='gpt-3.5-turbo', help='OpenAI model to use')
    parser.add_argument('--no-retrieval', action='store_true', help='Skip retrieval (direct generation)')
    parser.add_argument('--k', type=int, default=5, help='Number of examples to retrieve')
    parser.add_argument('--limit', type=int, help='Limit number of balls to process')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("CRICKET COMMENTARY GENERATOR")
    print("=" * 60 + "\n")
    
    # Load input data
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return
    
    print(f"Loading input from {input_path}...")
    with open(input_path, 'r') as f:
        input_data = json.load(f)
    
    if args.limit:
        input_data = input_data[:args.limit]
    
    print(f"✓ Loaded {len(input_data)} ball records\n")
    
    # Initialize RAG
    rag = CricketCommentaryRAG()
    rag.load_embedder()
    
    use_retrieval = not args.no_retrieval
    if use_retrieval:
        index_loaded = rag.load_index()
        if not index_loaded:
            print("WARNING: Index not loaded. Proceeding without retrieval.\n")
            use_retrieval = False
    
    # Setup LLM
    import os
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if api_key:
        rag.setup_llm(api_key=api_key, model=args.model)
    else:
        print("WARNING: No API key provided. Generated commentary will be placeholder.\n")
    
    # Generate commentary
    print("=" * 60)
    print("GENERATING COMMENTARY")
    print("=" * 60 + "\n")
    
    results = rag.generate_batch(
        input_data,
        use_retrieval=use_retrieval,
        k=args.k,
        verbose=True
    )
    
    # Save results
    output_path = Path(args.output)
    print(f"\nSaving results to {output_path}...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Saved {len(results)} results\n")
    
    # Print summary
    print("=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)
    print(f"\nProcessed: {len(results)} balls")
    print(f"Retrieval: {'Enabled' if use_retrieval else 'Disabled'}")
    if use_retrieval:
        print(f"Retrieved per query: {args.k}")
    print(f"Output: {output_path}")
    
    # Show a few examples
    print("\nExample outputs (first 2):\n")
    for i, result in enumerate(results[:2], 1):
        ball = result['ball_record']
        print(f"{i}. {ball['match_context']['format']}: {ball['bowler']['name']} to {ball['batsman']['name']}")
        print(f"   Outcome: {ball['delivery']['outcome']} - {ball['delivery']['runs']} runs")
        print(f"   Ground Truth: \"{result['ground_truth'][:100]}...\"")
        print(f"   Generated: \"{result['generated_commentary'][:100]}...\"")
        print()


if __name__ == "__main__":
    main()
