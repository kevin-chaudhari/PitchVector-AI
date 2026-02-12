"""
Cricket Commentary Data Preprocessing Pipeline
Prepares ball-by-ball data for RAG system training
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import re
from typing import Dict, List, Tuple
import json

class CommentaryPreprocessor:
    """Preprocesses cricket commentary data for RAG training"""
    
    def __init__(self, base_dir: str = "/Users/vrajchaudhari/Desktop/Commentary"):
        self.base_dir = Path(base_dir)
        self.match_metadata = None
        self.processed_data = []
        
    def load_match_metadata(self) -> pd.DataFrame:
        """Load the match metadata file"""
        print("Loading match metadata...")
        metadata_path = self.base_dir / "INTERNATIONAL_MATCH.csv"
        self.match_metadata = pd.read_csv(metadata_path)
        print(f"Loaded {len(self.match_metadata)} matches")
        return self.match_metadata
    
    def clean_player_name(self, name: str) -> str:
        """Clean player names by removing special characters"""
        if pd.isna(name) or name == "":
            return ""
        
        # Remove special unicode characters, keeping only alphanumeric and basic punctuation
        name = str(name)
        # Remove †, (c) markers
        name = re.sub(r'[†]', '', name)
        # Remove captain and keeper markers
        name = re.sub(r'\(c\)', '', name, flags=re.IGNORECASE)
        # Clean up extra spaces
        name = ' '.join(name.split())
        
        return name.strip()
    
    def clean_commentary_text(self, text: str) -> str:
        """Clean and normalize commentary text"""
        if pd.isna(text) or text == "":
            return ""
        
        text = str(text)
        # Remove HTML tags if any
        text = re.sub(r'<[^>]+>', '', text)
        # Normalize whitespace
        text = ' '.join(text.split())
        # Remove extra punctuation
        text = re.sub(r'\.{2,}', '.', text)
        
        return text.strip()
    
    def process_commentary_file(self, match_id: str) -> pd.DataFrame:
        """Process a single commentary CSV file"""
        commentary_path = self.base_dir / "COMMENTARY_INTL_MATCH" / "COMMENTARY_INTL_MATCH" / f"{match_id}_COMMENTARY.csv"
        
        if not commentary_path.exists():
            print(f"Commentary file not found for match {match_id}")
            return None
        
        try:
            df = pd.read_csv(commentary_path)
            
            # Clean player names
            df['Batsman_name'] = df['Batsman_name'].apply(self.clean_player_name)
            df['Other_Batsman_name'] = df['Other_Batsman_name'].apply(self.clean_player_name)
            df['Bowler_name'] = df['Bowler_name'].apply(self.clean_player_name)
            df['Other_Bowler_name'] = df['Other_Bowler_name'].apply(self.clean_player_name)
            df['Batting_Team_name'] = df['Batting_Team_name'].apply(self.clean_player_name)
            df['Bowling_Team_name'] = df['Bowling_Team_name'].apply(self.clean_player_name)
            
            # Clean commentary text
            df['Commentary'] = df['Commentary'].apply(self.clean_commentary_text)
            df['Commentary_short'] = df['Commentary_short'].apply(self.clean_commentary_text)
            
            # Remove rows with empty commentary
            df = df[df['Commentary'].str.len() > 0]
            
            # Add match_id column
            df['Match_id'] = match_id
            
            return df
            
        except Exception as e:
            print(f"Error processing match {match_id}: {str(e)}")
            return None
    
    def safe_float(self, value, default=0.0) -> float:
        """Safely convert value to float, returning default if conversion fails"""
        try:
            return float(value)
        except (ValueError, TypeError):
            return default
    
    def safe_int(self, value, default=0) -> int:
        """Safely convert value to int, returning default if conversion fails"""
        try:
            return int(float(value))
        except (ValueError, TypeError):
            return default
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract and engineer features for RAG input"""
        
        # Calculate derived features
        df['Current_Score'] = df['Score'].fillna('0/0')
        
        # Calculate partnership stats
        df['Partnership_runs'] = df['Batsman_runs'] + df['Other_Batsman_runs']
        df['Partnership_balls'] = df['Batsman_balls_faced'] + df['Other_Batsman_balls_faced']
        
        # Calculate over progress
        df['Over_progress'] = df['Over_ball'].astype(str) + '/6'
        
        # Clean innings labels
        df['Innings_clean'] = df['Innings'].str.replace(' innings', '').str.strip()
        
        # Convert problematic columns
        df['Innings_run_rate'] = pd.to_numeric(df['Innings_run_rate'], errors='coerce').fillna(0.0)
        
        # Fill missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        string_cols = df.select_dtypes(include=['object']).columns
        df[string_cols] = df[string_cols].fillna('')
        
        return df
    
    def create_rag_input_record(self, row: pd.Series, match_info: pd.Series) -> Dict:
        """Create a structured input record for RAG training"""
        
        return {
            # Match context
            "match_context": {
                "match_id": str(row['Match_id']),
                "format": match_info['Match_Type'] if match_info is not None else 'UNKNOWN',
                "batting_team": row['Batting_Team_name'],
                "bowling_team": row['Bowling_Team_name'],
                "venue": match_info['Ground'] if match_info is not None else '',
                "score": row['Current_Score'],
                "innings": row['Innings_clean'],
                "over": self.safe_int(row['Over_number']),
                "ball": self.safe_int(row['Over_ball']),
                "total_runs": self.safe_int(row['Innings_runs']),
                "wickets": self.safe_int(row['Innings_wickets']),
                "run_rate": self.safe_float(row['Innings_run_rate'])
            },
            
            # Batsman state
            "batsman": {
                "name": row['Batsman_name'],
                "id": str(row['Batsman_id']),
                "runs": self.safe_int(row['Batsman_runs']),
                "balls_faced": self.safe_int(row['Batsman_balls_faced']),
                "fours": self.safe_int(row['Batsman_four']),
                "sixes": self.safe_int(row['Batsman_sixes']),
                "strike_rate": round(self.safe_float(row['Batsman_runs']) / self.safe_float(row['Batsman_balls_faced']) * 100, 2) if self.safe_float(row['Batsman_balls_faced']) > 0 else 0.0
            },
            
            # Bowler state
            "bowler": {
                "name": row['Bowler_name'],
                "id": str(row['Bowler_id']),
                "overs": self.safe_float(row['Bowler_over']),
                "maidens": self.safe_int(row['Bowler_maiden']),
                "runs": self.safe_int(row['Bowler_conceded']),
                "wickets": self.safe_int(row['Bowler_wickets']),
                "balls": self.safe_int(row['Bowler_balls']),
                "economy": round(self.safe_float(row['Bowler_conceded']) / self.safe_float(row['Bowler_over']), 2) if self.safe_float(row['Bowler_over']) > 0 else 0.0
            },
            
            # Non-striker
            "partnership": {
                "partner_name": row['Other_Batsman_name'],
                "partner_runs": self.safe_int(row['Other_Batsman_runs']),
                "partner_balls": self.safe_int(row['Other_Batsman_balls_faced']),
                "partnership_runs": self.safe_int(row['Partnership_runs']),
                "partnership_balls": self.safe_int(row['Partnership_balls'])
            },
            
            # Delivery outcome
            "delivery": {
                "outcome": row['PlayType_description'],
                "runs": self.safe_int(row['Total_Runs_on_delivery']),
                "dismissal": bool(row['Dismissal_is_true']),
                "dismissal_type": row['Dismissal_type'] if row['Dismissal_is_true'] else '',
                "dismissal_text": row['Dismissal_text'] if row['Dismissal_is_true'] else ''
            },
            
            # Over state
            "over_state": {
                "over_runs": self.safe_int(row['Over_runs']),
                "over_wickets": self.safe_int(row['Over_wickets']),
                "over_complete": bool(row['Over_complete'])
            },
            
            # Target output (ground truth)
            "output": {
                "commentary": row['Commentary'],
                "commentary_short": row['Commentary_short']
            }
        }
    
    def process_all_matches(self, limit: int = None) -> List[Dict]:
        """Process all matches and create RAG training data"""
        
        print("\n=== Starting Data Preprocessing ===\n")
        
        # Load match metadata
        self.load_match_metadata()
        
        # Get list of commentary files
        commentary_dir = self.base_dir / "COMMENTARY_INTL_MATCH" / "COMMENTARY_INTL_MATCH"
        commentary_files = list(commentary_dir.glob("*_COMMENTARY.csv"))
        
        if limit:
            commentary_files = commentary_files[:limit]
        
        print(f"Processing {len(commentary_files)} matches...\n")
        
        all_records = []
        successful_matches = 0
        
        for idx, file_path in enumerate(commentary_files, 1):
            # Extract match_id from filename
            match_id = file_path.stem.replace('_COMMENTARY', '')
            
            print(f"[{idx}/{len(commentary_files)}] Processing match {match_id}...")
            
            # Process commentary file
            df = self.process_commentary_file(match_id)
            
            if df is None or len(df) == 0:
                print(f"  ⚠️  Skipped (no data)")
                continue
            
            # Extract features
            df = self.extract_features(df)
            
            # Get match info from metadata
            match_info = self.match_metadata[
                self.match_metadata['Match_number'] == float(match_id)
            ]
            match_info = match_info.iloc[0] if len(match_info) > 0 else None
            
            # Create structured records
            for _, row in df.iterrows():
                record = self.create_rag_input_record(row, match_info)
                all_records.append(record)
            
            successful_matches += 1
            print(f"  ✓ Processed {len(df)} balls")
        
        print(f"\n=== Preprocessing Complete ===")
        print(f"Matches processed: {successful_matches}/{len(commentary_files)}")
        print(f"Total ball records: {len(all_records)}")
        
        self.processed_data = all_records
        return all_records
    
    def save_processed_data(self, output_path: str = None):
        """Save the processed data to JSON file"""
        
        if output_path is None:
            output_path = self.base_dir / "processed_commentary_data.json"
        
        print(f"\nSaving processed data to {output_path}...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.processed_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved {len(self.processed_data)} records")
        
        # Also save a sample for inspection
        sample_path = self.base_dir / "sample_processed_data.json"
        with open(sample_path, 'w', encoding='utf-8') as f:
            json.dump(self.processed_data[:100], f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved sample (100 records) to {sample_path}")
    
    def generate_statistics(self) -> Dict:
        """Generate statistics about the processed data"""
        
        if not self.processed_data:
            print("No processed data available")
            return {}
        
        print("\n=== Data Statistics ===\n")
        
        stats = {
            "total_balls": len(self.processed_data),
            "unique_batsmen": len(set(r['batsman']['name'] for r in self.processed_data)),
            "unique_bowlers": len(set(r['bowler']['name'] for r in self.processed_data)),
            "unique_teams": len(set(r['match_context']['batting_team'] for r in self.processed_data)),
            "match_formats": {},
            "delivery_outcomes": {},
            "avg_commentary_length": 0,
            "dismissals": 0
        }
        
        # Calculate additional stats
        commentary_lengths = []
        
        for record in self.processed_data:
            # Format counts
            fmt = record['match_context']['format']
            stats['match_formats'][fmt] = stats['match_formats'].get(fmt, 0) + 1
            
            # Outcome counts
            outcome = record['delivery']['outcome']
            stats['delivery_outcomes'][outcome] = stats['delivery_outcomes'].get(outcome, 0) + 1
            
            # Commentary length
            commentary_lengths.append(len(record['output']['commentary']))
            
            # Dismissals
            if record['delivery']['dismissal']:
                stats['dismissals'] += 1
        
        stats['avg_commentary_length'] = int(np.mean(commentary_lengths))
        stats['min_commentary_length'] = int(np.min(commentary_lengths))
        stats['max_commentary_length'] = int(np.max(commentary_lengths))
        
        # Print statistics
        print(f"Total balls: {stats['total_balls']:,}")
        print(f"Unique batsmen: {stats['unique_batsmen']}")
        print(f"Unique bowlers: {stats['unique_bowlers']}")
        print(f"Unique teams: {stats['unique_teams']}")
        print(f"Total dismissals: {stats['dismissals']}")
        print(f"\nMatch Formats:")
        for fmt, count in stats['match_formats'].items():
            print(f"  {fmt}: {count:,}")
        
        print(f"\nCommentary Length:")
        print(f"  Average: {stats['avg_commentary_length']} characters")
        print(f"  Min: {stats['min_commentary_length']} characters")
        print(f"  Max: {stats['max_commentary_length']} characters")
        
        print(f"\nTop 10 Delivery Outcomes:")
        sorted_outcomes = sorted(stats['delivery_outcomes'].items(), 
                                key=lambda x: x[1], reverse=True)[:10]
        for outcome, count in sorted_outcomes:
            print(f"  {outcome}: {count:,}")
        
        return stats


def main():
    """Main preprocessing pipeline"""
    
    # Initialize preprocessor
    preprocessor = CommentaryPreprocessor()
    
    # Process a sample first (10 matches)
    print("Processing sample of 10 matches first...\n")
    records = preprocessor.process_all_matches(limit=10)
    
    # Generate statistics
    stats = preprocessor.generate_statistics()
    
    # Save processed data
    preprocessor.save_processed_data(
        output_path="/Users/vrajchaudhari/Desktop/Commentary/sample_processed_10.json"
    )
    
    print("\n" + "="*50)
    print("Sample processing complete!")
    print("="*50)
    
    # Ask if user wants to process all
    print("\nTo process ALL matches, uncomment the following line in the script:")
    print("# records = preprocessor.process_all_matches()")


if __name__ == "__main__":
    main()
