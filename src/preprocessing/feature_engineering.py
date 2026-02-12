"""
Advanced Feature Engineering for Cricket Commentary RAG System
Adds contextual features like recent form, pressure indicators, and match situation
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List
from collections import deque

class AdvancedFeatureEngineer:
    """Adds advanced contextual features to ball-by-ball data"""
    
    def __init__(self, data_path: str = "/Users/vrajchaudhari/Desktop/Commentary"):
        self.data_path = Path(data_path)
        self.data = None
        
    def load_data(self):
        """Load processed data"""
        print("Loading processed data...")
        with open(self.data_path / "processed_commentary_full.json", 'r') as f:
            self.data = json.load(f)
        print(f"Loaded {len(self.data):,} records\n")
    
    def add_recent_form_features(self, lookback: int = 10) -> None:
        """Add features about recent deliveries (last N balls)"""
        
        print(f"Adding recent form features (lookback={lookback})...")
        
        # Group by match and innings
        match_innings_groups = {}
        
        for i, record in enumerate(self.data):
            match_id = record['match_context']['match_id']
            innings = record['match_context']['innings']
            key = f"{match_id}_{innings}"
            
            if key not in match_innings_groups:
                match_innings_groups[key] = []
            match_innings_groups[key].append(i)
        
        # Process each match-innings group
        for key, indices in match_innings_groups.items():
            recent_queue = deque(maxlen=lookback)
            
            for idx in indices:
                record = self.data[idx]
                
                # Calculate features from recent deliveries
                if len(recent_queue) > 0:
                    recent_runs = [r['runs'] for r in recent_queue]
                    recent_outcomes = [r['outcome'] for r in recent_queue]
                    
                    # Momentum features
                    record['recent_form'] = {
                        'last_n_balls': len(recent_queue),
                        'runs_last_n': sum(recent_runs),
                        'avg_runs_last_n': round(np.mean(recent_runs), 2) if recent_runs else 0,
                        'dot_balls_last_n': sum(1 for r in recent_runs if r == 0),
                        'boundaries_last_n': sum(1 for r in recent_runs if r >= 4),
                        'sixes_last_n': sum(1 for r in recent_runs if r == 6),
                        'wickets_last_n': sum(1 for r in recent_queue if r['dismissal'])
                    }
                else:
                    record['recent_form'] = {
                        'last_n_balls': 0,
                        'runs_last_n': 0,
                        'avg_runs_last_n': 0,
                        'dot_balls_last_n': 0,
                        'boundaries_last_n': 0,
                        'sixes_last_n': 0,
                        'wickets_last_n': 0
                    }
                
                # Add current delivery to queue
                recent_queue.append({
                    'runs': record['delivery']['runs'],
                    'outcome': record['delivery']['outcome'],
                    'dismissal': record['delivery']['dismissal']
                })
        
        print("✓ Recent form features added")
    
    def add_pressure_indicators(self) -> None:
        """Add pressure and momentum indicators"""
        
        print("Adding pressure indicators...")
        
        for record in self.data:
            match_format = record['match_context']['format']
            total_runs = record['match_context']['total_runs']
            wickets = record['match_context']['wickets']
            over = record['match_context']['over']
            
            # Calculate pressure indicators
            pressure = {}
            
            # Wickets fallen (pressure on batting)
            pressure['wickets_pressure'] = min(wickets / 10.0, 1.0)
            
            # Run rate comparison (for limited overs)
            if match_format in ['T20I', 'ODI', 'IPL', 'BBL', 'PSL']:
                current_rr = record['match_context']['run_rate']
                
                # Expected run rates by format
                expected_rr = {
                    'T20I': 8.0, 'IPL': 8.5, 'BBL': 8.0, 'PSL': 8.0,
                    'ODI': 5.5
                }
                exp_rr = expected_rr.get(match_format, 6.0)
                
                pressure['rr_pressure'] = max(0, (exp_rr - current_rr) / exp_rr)
                pressure['ahead_of_rr'] = current_rr > exp_rr
            else:
                pressure['rr_pressure'] = 0
                pressure['ahead_of_rr'] = False
            
            # Dot ball pressure
            if 'recent_form' in record:
                dot_rate = record['recent_form']['dot_balls_last_n'] / max(record['recent_form']['last_n_balls'], 1)
                pressure['dot_ball_pressure'] = dot_rate
            else:
                pressure['dot_ball_pressure'] = 0
            
            # Overall pressure score (0-1)
            pressure['overall_pressure'] = round(
                (pressure['wickets_pressure'] * 0.4 + 
                 pressure['rr_pressure'] * 0.3 + 
                 pressure['dot_ball_pressure'] * 0.3), 2
            )
            
            record['pressure'] = pressure
        
        print("✓ Pressure indicators added")
    
    def add_match_phase_features(self) -> None:
        """Add match phase/situation features"""
        
        print("Adding match phase features...")
        
        for record in self.data:
            match_format = record['match_context']['format']
            over = record['match_context']['over']
            wickets = record['match_context']['wickets']
            innings = record['match_context']['innings']
            
            phase = {}
            
            # Determine phase based on format
            if match_format in ['T20I', 'IPL', 'BBL', 'PSL']:
                total_overs = 20
                if over <= 6:
                    phase['phase'] = 'powerplay'
                elif over <= 15:
                    phase['phase'] = 'middle_overs'
                else:
                    phase['phase'] = 'death_overs'
            elif match_format == 'ODI':
                total_overs = 50
                if over <= 10:
                    phase['phase'] = 'powerplay'
                elif over <= 40:
                    phase['phase'] = 'middle_overs'
                else:
                    phase['phase'] = 'death_overs'
            else:  # Test match
                # Based on session/day
                session = record['match_context'].get('Innings_session', 1)
                day = record['match_context'].get('Innings_day', 1)
                
                phase['phase'] = 'test_match'
                phase['session'] = session
                phase['day'] = day
                total_overs = None
            
            # Progress through innings
            if total_overs:
                phase['innings_progress'] = round(over / total_overs, 2)
            else:
                phase['innings_progress'] = 0
            
            # New batsman flag
            batsman_balls = record['batsman']['balls_faced']
            phase['new_batsman'] = batsman_balls <= 5
            
            # Tail enders batting
            phase['tail_batting'] = wickets >= 7
            
            # Partnership development
            partnership_balls = record['partnership']['partnership_balls']
            if partnership_balls < 10:
                phase['partnership_stage'] = 'new'
            elif partnership_balls < 50:
                phase['partnership_stage'] = 'developing'
            else:
                phase['partnership_stage'] = 'established'
            
            record['match_phase'] = phase
        
        print("✓ Match phase features added")
    
    def add_batsman_bowler_matchup(self) -> None:
        """Add batsman-bowler matchup statistics"""
        
        print("Adding batsman-bowler matchup features...")
        
        # Build matchup history
        matchup_stats = {}
        
        for record in self.data:
            batsman = record['batsman']['name']
            bowler = record['bowler']['name']
            matchup_key = f"{batsman}_vs_{bowler}"
            
            if matchup_key not in matchup_stats:
                matchup_stats[matchup_key] = {
                    'balls': 0,
                    'runs': 0,
                    'dismissals': 0,
                    'boundaries': 0
                }
            
            # Update stats
            matchup_stats[matchup_key]['balls'] += 1
            matchup_stats[matchup_key]['runs'] += record['delivery']['runs']
            if record['delivery']['dismissal']:
                matchup_stats[matchup_key]['dismissals'] += 1
            if record['delivery']['runs'] >= 4:
                matchup_stats[matchup_key]['boundaries'] += 1
        
        # Add matchup features to each record
        for record in self.data:
            batsman = record['batsman']['name']
            bowler = record['bowler']['name']
            matchup_key = f"{batsman}_vs_{bowler}"
            
            stats = matchup_stats.get(matchup_key, {
                'balls': 0, 'runs': 0, 'dismissals': 0, 'boundaries': 0
            })
            
            matchup = {
                'balls_faced_vs_bowler': stats['balls'],
                'runs_vs_bowler': stats['runs'],
                'dismissals_vs_bowler': stats['dismissals'],
                'sr_vs_bowler': round(stats['runs'] / stats['balls'] * 100, 2) if stats['balls'] > 0 else 0,
                'boundaries_vs_bowler': stats['boundaries']
            }
            
            record['matchup'] = matchup
        
        print("✓ Batsman-bowler matchup features added")
    
    def add_bowling_spell_features(self) -> None:
        """Add features about current bowling spell"""
        
        print("Adding bowling spell features...")
        
        # Track bowling spells
        for record in self.data:
            bowler_overs = record['bowler']['overs']
            bowler_runs = record['bowler']['runs']
            bowler_wickets = record['bowler']['wickets']
            bowler_maidens = record['bowler']['maidens']
            
            spell = {
                'economy': record['bowler']['economy'],
                'is_economical': record['bowler']['economy'] < 4.0,
                'is_expensive': record['bowler']['economy'] > 8.0,
                'wickets_in_spell': bowler_wickets,
                'on_hat_trick': False  # TODO: track consecutive wickets
            }
            
            # Spell length categorization
            if bowler_overs < 2:
                spell['spell_stage'] = 'opening'
            elif bowler_overs < 6:
                spell['spell_stage'] = 'middle'
            else:
                spell['spell_stage'] = 'long'
            
            record['bowling_spell'] = spell
        
        print("✓ Bowling spell features added")
    
    def add_contextual_tags(self) -> None:
        """Add high-level contextual tags for commentary prompts"""
        
        print("Adding contextual tags...")
        
        for record in self.data:
            tags = []
            
            # Outcome-based tags
            outcome = record['delivery']['outcome']
            runs = record['delivery']['runs']
            
            if outcome == 'out':
                tags.append('WICKET')
            if runs == 6:
                tags.append('SIX')
            elif runs == 4:
                tags.append('FOUR')
            elif runs == 0:
                tags.append('DOT_BALL')
            
            # Pressure tags
            if 'pressure' in record:
                if record['pressure']['overall_pressure'] > 0.7:
                    tags.append('HIGH_PRESSURE')
                elif record['pressure']['overall_pressure'] < 0.3:
                    tags.append('LOW_PRESSURE')
            
            # Phase tags
            if 'match_phase' in record:
                phase = record['match_phase']['phase']
                tags.append(f"PHASE_{phase.upper()}")
                
                if record['match_phase']['new_batsman']:
                    tags.append('NEW_BATSMAN')
                
                if record['match_phase']['tail_batting']:
                    tags.append('TAIL_BATTING')
            
            # Momentum tags
            if 'recent_form' in record:
                if record['recent_form']['boundaries_last_n'] >= 3:
                    tags.append('MOMENTUM_BATTING')
                elif record['recent_form']['dot_balls_last_n'] >= 5:
                    tags.append('MOMENTUM_BOWLING')
            
            # Milestone tags
            batsman_runs = record['batsman']['runs']
            if batsman_runs in [49, 50, 99, 100, 149, 150, 199, 200]:
                tags.append('MILESTONE_APPROACHING')
            
            record['contextual_tags'] = tags
        
        print("✓ Contextual tags added")
    
    def engineer_all_features(self):
        """Run all feature engineering steps"""
        
        print("\n" + "=" * 60)
        print("ADVANCED FEATURE ENGINEERING")
        print("=" * 60 + "\n")
        
        # Load data
        self.load_data()
        
        # Add all features
        self.add_recent_form_features(lookback=10)
        self.add_pressure_indicators()
        self.add_match_phase_features()
        self.add_batsman_bowler_matchup()
        self.add_bowling_spell_features()
        self.add_contextual_tags()
        
        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING COMPLETE")
        print("=" * 60)
    
    def save_enriched_data(self, output_filename: str = "processed_commentary_enriched.json"):
        """Save data with engineered features"""
        
        output_path = self.data_path / output_filename
        
        print(f"\nSaving enriched data to {output_path}...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved {len(self.data):,} enriched records")
        
        # Save a sample for inspection
        sample_path = self.data_path / "sample_enriched_data.json"
        with open(sample_path, 'w', encoding='utf-8') as f:
            json.dump(self.data[:50], f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved sample to {sample_path}")
    
    def generate_feature_summary(self):
        """Generate summary of engineered features"""
        
        print("\n" + "=" * 60)
        print("FEATURE SUMMARY")
        print("=" * 60 + "\n")
        
        # Sample record to show features
        sample = self.data[100]  # Pick a random representative record
        
        print("Example Enriched Record Structure:")
        print("\n1. Original Features:")
        print(f"   - Match context: {list(sample['match_context'].keys())}")
        print(f"   - Batsman: {list(sample['batsman'].keys())}")
        print(f"   - Bowler: {list(sample['bowler'].keys())}")
        print(f"   - Delivery: {list(sample['delivery'].keys())}")
        
        print("\n2. New Features:")
        if 'recent_form' in sample:
            print(f"   - Recent form: {list(sample['recent_form'].keys())}")
        if 'pressure' in sample:
            print(f"   - Pressure indicators: {list(sample['pressure'].keys())}")
        if 'match_phase' in sample:
            print(f"   - Match phase: {list(sample['match_phase'].keys())}")
        if 'matchup' in sample:
            print(f"   - Batsman-bowler matchup: {list(sample['matchup'].keys())}")
        if 'bowling_spell' in sample:
            print(f"   - Bowling spell: {list(sample['bowling_spell'].keys())}")
        if 'contextual_tags' in sample:
            print(f"   - Contextual tags: {sample['contextual_tags']}")
        
        # Tag distribution
        print("\n3. Tag Distribution (sample of 1000 records):")
        tag_counts = {}
        for record in self.data[:1000]:
            for tag in record.get('contextual_tags', []):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        
        for tag, count in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:15]:
            print(f"   {tag:25s}: {count:4d}")
        
        print(f"\nTotal features per record: ~{len(sample.keys()) + sum(len(v) if isinstance(v, dict) else 0 for v in sample.values())}")


def main():
    """Main execution"""
    
    engineer = AdvancedFeatureEngineer()
    
    # Engineer all features
    engineer.engineer_all_features()
    
    # Generate summary
    engineer.generate_feature_summary()
    
    # Save enriched data
    engineer.save_enriched_data()
    
    print("\n" + "=" * 60)
    print("READY FOR RAG TRAINING!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Review sample_enriched_data.json to verify features")
    print("2. Create training/validation split")
    print("3. Set up RAG pipeline (embedding + LLM)")
    print("4. Fine-tune on cricket commentary")


if __name__ == "__main__":
    main()
