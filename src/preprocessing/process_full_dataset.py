"""
Process all matches and extract player/team statistics for RAG system
This script processes the full dataset in batches to avoid memory issues
"""

from preprocess_data import CommentaryPreprocessor
import json
from collections import Counter
from pathlib import Path

def process_all_data():
    """Process all matches with progress tracking"""
    
    preprocessor = CommentaryPreprocessor()
    
    print("=" * 60)
    print("FULL DATASET PROCESSING")
    print("=" * 60)
    
    # Process all matches
    records = preprocessor.process_all_matches()
    
    # Generate comprehensive statistics
    stats = preprocessor.generate_statistics()
    
    # Save processed data
    output_path = Path("/Users/vrajchaudhari/Desktop/Commentary/processed_commentary_full.json")
    preprocessor.save_processed_data(output_path)
    
    # Save statistics
    stats_path = Path("/Users/vrajchaudhari/Desktop/Commentary/dataset_statistics.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n✓ Statistics saved to {stats_path}")
    
    return records, stats

def extract_player_lists():
    """Extract unique batsmen and bowlers for player mapping"""
    
    print("\n" + "=" * 60)
    print("EXTRACTING PLAYER LISTS")
    print("=" * 60 + "\n")
    
    data_path = Path("/Users/vrajchaudhari/Desktop/Commentary/processed_commentary_full.json")
    
    if not data_path.exists():
        print("Please run process_all_data() first!")
        return
    
    print("Loading processed data...")
    with open(data_path, 'r') as f:
        records = json.load(f)
    
    print(f"Loaded {len(records):,} ball records\n")
    
    # Extract batsmen and bowlers
    batsmen = Counter()
    bowlers = Counter()
    teams = Counter()
    
    for record in records:
        # Batsmen
        bat_name = record['batsman']['name']
        if bat_name:
            batsmen[bat_name] += 1
        
        # Bowlers
        bowl_name = record['bowler']['name']
        if bowl_name:
            bowlers[bowl_name] += 1
        
        # Teams
        teams[record['match_context']['batting_team']] += 1
        teams[record['match_context']['bowling_team']] += 1
    
    # Save player lists
    players_data = {
        "batsmen": [
            {"name": name, "balls_faced": count}
            for name, count in batsmen.most_common()
        ],
        "bowlers": [
            {"name": name, "balls_bowled": count}
            for name, count in bowlers.most_common()
        ],
        "teams": [
            {"name": name, "balls": count}
            for name, count in teams.most_common()
        ]
    }
    
    output_path = Path("/Users/vrajchaudhari/Desktop/Commentary/player_lists.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(players_data, f, indent=2, ensure_ascii=False)
    
    print(f"Player Statistics:")
    print(f"  Total unique batsmen: {len(batsmen)}")
    print(f"  Total unique bowlers: {len(bowlers)}")
    print(f"  Total unique teams: {len(teams)}")
    
    print(f"\n✓ Player lists saved to {output_path}")
    
    # Show top players
    print(f"\nTop 20 Batsmen (by balls faced):")
    for i, (name, count) in enumerate(batsmen.most_common(20), 1):
        print(f"  {i:2d}. {name:30s} - {count:6,} balls")
    
    print(f"\nTop 20 Bowlers (by balls bowled):")
    for i, (name, count) in enumerate(bowlers.most_common(20), 1):
        print(f"  {i:2d}. {name:30s} - {count:6,} balls")
    
    return players_data


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--extract-players":
        # Just extract players from existing data
        extract_player_lists()
    else:
        # Process full dataset
        print("Starting full dataset processing...")
        print("This may take several minutes...\n")
        
        records, stats = process_all_data()
        
        print(f"\n{'=' * 60}")
        print("Extracting player lists from processed data...")
        print('=' * 60)
        
        # Now extract player lists
        extract_player_lists()
        
        print(f"\n{'=' * 60}")
        print("PROCESSING COMPLETE!")
        print('=' * 60)
        print(f"\nOutput files:")
        print(f"  1. processed_commentary_full.json - Full processed dataset")
        print(f"  2. dataset_statistics.json - Dataset statistics")
        print(f"  3. player_lists.json - Player lists for mapping")
        print(f"  4. sample_processed_data.json - Sample (100 records)")
