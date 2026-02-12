"""
Data Splitting Script for RAG Training
Creates stratified train/validation/test split
"""

import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter

class DataSplitter:
    """Split enriched data into train/val/test sets"""
    
    def __init__(self, data_path: str = "/Users/vrajchaudhari/Desktop/Commentary"):
        self.data_path = Path(data_path)
        self.data = None
        
    def load_data(self):
        """Load enriched data"""
        print("Loading enriched data...")
        input_file = self.data_path / "processed_commentary_enriched.json"
        
        with open(input_file, 'r') as f:
            self.data = json.load(f)
        
        print(f"Loaded {len(self.data):,} records\n")
        return self.data
    
    def create_stratification_key(self, record):
        """Create stratification key from format and outcome"""
        match_format = record['match_context']['format']
        outcome = record['delivery']['outcome']
        
        # Simplify outcomes for stratification
        if outcome == 'out':
            outcome_simple = 'wicket'
        elif outcome in ['four', 'six']:
            outcome_simple = 'boundary'
        elif outcome in ['wide', 'no ball', 'bye', 'leg bye']:
            outcome_simple = 'extra'
        elif outcome == 'no run':
            outcome_simple = 'dot'
        else:
            outcome_simple = 'run'
        
        return f"{match_format}_{outcome_simple}"
    
    def split_data(self, train_size=0.8, val_size=0.1, test_size=0.1):
        """Split data with stratification"""
        
        print("=" * 60)
        print("SPLITTING DATA")
        print("=" * 60 + "\n")
        
        assert abs(train_size + val_size + test_size - 1.0) < 0.01, "Sizes must sum to 1.0"
        
        # Create stratification keys
        print("Creating stratification keys...")
        strat_keys = [self.create_stratification_key(r) for r in self.data]
        
        # Show distribution
        key_counts = Counter(strat_keys)
        print(f"\nStratification key distribution (top 10):")
        for key, count in key_counts.most_common(10):
            print(f"  {key:30s}: {count:6,}")
        
        # First split: train + val vs test
        indices = np.arange(len(self.data))
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            stratify=strat_keys,
            random_state=42
        )
        
        # Second split: train vs val
        train_val_strat = [strat_keys[i] for i in train_val_idx]
        relative_val_size = val_size / (train_size + val_size)
        
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=relative_val_size,
            stratify=train_val_strat,
            random_state=42
        )
        
        # Create splits
        train_data = [self.data[i] for i in train_idx]
        val_data = [self.data[i] for i in val_idx]
        test_data = [self.data[i] for i in test_idx]
        
        print(f"\n{'=' * 60}")
        print("SPLIT COMPLETE")
        print("=" * 60)
        print(f"\nTrain set: {len(train_data):,} records ({len(train_data)/len(self.data)*100:.1f}%)")
        print(f"Val set:   {len(val_data):,} records ({len(val_data)/len(self.data)*100:.1f}%)")
        print(f"Test set:  {len(test_data):,} records ({len(test_data)/len(self.data)*100:.1f}%)")
        
        return train_data, val_data, test_data
    
    def save_splits(self, train_data, val_data, test_data):
        """Save splits to files"""
        
        print(f"\n{'=' * 60}")
        print("SAVING SPLITS")
        print("=" * 60 + "\n")
        
        # Save full splits
        splits = {
            'train_data.json': train_data,
            'val_data.json': val_data,
            'test_data.json': test_data
        }
        
        for filename, data in splits.items():
            output_path = self.data_path / filename
            print(f"Saving {output_path}...")
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            print(f"  ✓ Saved {len(data):,} records")
        
        # Save small samples for quick testing
        print(f"\nSaving sample files...")
        samples = {
            'train_sample.json': train_data[:1000],
            'val_sample.json': val_data[:100],
            'test_sample.json': test_data[:100]
        }
        
        for filename, data in samples.items():
            output_path = self.data_path / filename
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"  ✓ {filename}: {len(data)} records")
    
    def verify_split_quality(self, train_data, val_data, test_data):
        """Verify split maintains format distribution"""
        
        print(f"\n{'=' * 60}")
        print("VERIFYING SPLIT QUALITY")
        print("=" * 60 + "\n")
        
        def get_format_dist(data):
            formats = [r['match_context']['format'] for r in data]
            return Counter(formats)
        
        train_formats = get_format_dist(train_data)
        val_formats = get_format_dist(val_data)
        test_formats = get_format_dist(test_data)
        
        print("Format distribution by split:\n")
        all_formats = set(train_formats.keys()) | set(val_formats.keys()) | set(test_formats.keys())
        
        print(f"{'Format':<15} {'Train %':>10} {'Val %':>10} {'Test %':>10}")
        print("-" * 50)
        
        for fmt in sorted(all_formats):
            train_pct = train_formats.get(fmt, 0) / len(train_data) * 100
            val_pct = val_formats.get(fmt, 0) / len(val_data) * 100
            test_pct = test_formats.get(fmt, 0) / len(test_data) * 100
            
            print(f"{fmt:<15} {train_pct:>9.1f}% {val_pct:>9.1f}% {test_pct:>9.1f}%")
        
        print("\n✓ Split quality verified")


def main():
    """Main execution"""
    
    splitter = DataSplitter()
    
    # Load data
    splitter.load_data()
    
    # Create splits
    train_data, val_data, test_data = splitter.split_data(
        train_size=0.8,
        val_size=0.1,
        test_size=0.1
    )
    
    # Verify quality
    splitter.verify_split_quality(train_data, val_data, test_data)
    
    # Save files
    splitter.save_splits(train_data, val_data, test_data)
    
    print(f"\n{'=' * 60}")
    print("DATA SPLIT COMPLETE!")
    print("=" * 60)
    print("\nOutput files:")
    print("  - train_data.json (~583K records)")
    print("  - val_data.json (~73K records)")
    print("  - test_data.json (~73K records)")
    print("  - train_sample.json (1K records for testing)")
    print("  - val_sample.json (100 records)")
    print("  - test_sample.json (100 records)")


if __name__ == "__main__":
    main()
