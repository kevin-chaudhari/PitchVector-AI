"""
Player Role Taxonomy Generator
Analyzes the dataset to classify players by role for accurate player mapping
"""

import json
import pandas as pd
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

class PlayerRoleTaxonomy:
    """Classifies players into roles based on their statistics"""
    
    def __init__(self, data_path: str = "/Users/vrajchaudhari/Desktop/Commentary"):
        self.data_path = Path(data_path)
        self.processed_data = None
        self.player_roles = {
            'batsmen': {},
            'bowlers': {},
            'all_rounders': []
        }
        
    def load_data(self):
        """Load the processed data"""
        print("Loading processed data...")
        with open(self.data_path / "processed_commentary_full.json", 'r') as f:
            self.processed_data = json.load(f)
        print(f"Loaded {len(self.processed_data):,} records\n")
    
    def analyze_batsman_role(self, batsman_name: str) -> str:
        """Determine batsman role based on when they bat in innings"""
        
        # Collect batting positions (wickets fallen when they came in)
        batting_positions = []
        
        for record in self.processed_data:
            if record['batsman']['name'] == batsman_name:
                # Wickets fallen = current innings position
                wickets = record['match_context']['wickets']
                batting_positions.append(wickets)
        
        if not batting_positions:
            return "unknown"
        
        # Calculate average batting position
        avg_position = sum(batting_positions) / len(batting_positions)
        
        # Classify based on average position
        if avg_position < 0.5:  # Comes in early
            return "opener"
        elif avg_position < 2.5:
            return "top_order"
        elif avg_position < 5.5:
            return "middle_order"
        else:
            return "lower_order"
    
    def analyze_bowler_type(self, bowler_name: str) -> Tuple[str, Dict]:
        """Determine bowler type based on economy, wickets, etc."""
        
        total_overs = 0
        total_runs = 0
        total_wickets = 0
        total_maidens = 0
        match_types = defaultdict(int)
        
        for record in self.processed_data:
            if record['bowler']['name'] == bowler_name:
                total_overs += record['bowler']['overs']
                total_runs += record['bowler']['runs']
                total_wickets += record['bowler']['wickets']
                total_maidens += record['bowler']['maidens']
                match_types[record['match_context']['format']] += 1
        
        if total_overs == 0:
            return "unknown", {}
        
        # Calculate stats
        economy = total_runs / total_overs if total_overs > 0 else 0
        wicket_rate = total_wickets / total_overs if total_overs > 0 else 0
        maiden_rate = total_maidens / total_overs if total_overs > 0 else 0
        
        # Classify bowler type
        # Spinners typically have lower economy in Tests, higher maiden rates
        # Fast bowlers have higher economy but better wicket rates
        
        bowler_type = "medium"  # default
        
        # Simple heuristic classification
        if maiden_rate > 0.25 and wicket_rate < 0.15:
            bowler_type = "spin"  # Economical, patient bowling
        elif economy > 3.5:
            bowler_type = "fast"  # Higher economy suggests pace
        elif wicket_rate > 0.2:
            bowler_type = "fast"  # High wicket rate suggests strike bowler
        else:
            bowler_type = "medium"
        
        stats = {
            'economy': round(economy, 2),
            'wicket_rate': round(wicket_rate, 3),
            'maiden_rate': round(maiden_rate, 3),
            'total_overs': round(total_overs, 1),
            'total_wickets': total_wickets,
            'primary_format': max(match_types.items(), key=lambda x: x[1])[0]
        }
        
        return bowler_type, stats
    
    def is_all_rounder(self, player_name: str) -> bool:
        """Check if player is an all-rounder (both bats and bowls significantly)"""
        
        balls_faced = 0
        balls_bowled = 0
        
        for record in self.processed_data:
            if record['batsman']['name'] == player_name:
                balls_faced += 1
            if record['bowler']['name'] == player_name:
                balls_bowled += 1
        
        # All-rounder if they have significant contribution in both
        # Using thresholds: 500+ balls faced AND 500+ balls bowled
        return balls_faced >= 500 and balls_bowled >= 500
    
    def build_taxonomy(self):
        """Build complete player role taxonomy"""
        
        print("=" * 60)
        print("BUILDING PLAYER ROLE TAXONOMY")
        print("=" * 60 + "\n")
        
        # Load player lists
        with open(self.data_path / "player_lists.json", 'r') as f:
            player_lists = json.load(f)
        
        batsmen = player_lists['batsmen']
        bowlers = player_lists['bowlers']
        
        print(f"Analyzing {len(batsmen)} batsmen...")
        
        # Analyze batsmen (top 200 by balls faced for manageable size)
        batsman_taxonomy = []
        for i, player in enumerate(batsmen[:200], 1):
            name = player['name']
            balls_faced = player['balls_faced']
            
            if i % 50 == 0:
                print(f"  Processed {i}/200 batsmen...")
            
            role = self.analyze_batsman_role(name)
            is_ar = self.is_all_rounder(name)
            
            batsman_taxonomy.append({
                'name': name,
                'balls_faced': balls_faced,
                'role': role,
                'all_rounder': is_ar
            })
        
        print(f"\nAnalyzing {len(bowlers)} bowlers...")
        
        # Analyze bowlers (top 200 by balls bowled)
        bowler_taxonomy = []
        for i, player in enumerate(bowlers[:200], 1):
            name = player['name']
            balls_bowled = player['balls_bowled']
            
            if i % 50 == 0:
                print(f"  Processed {i}/200 bowlers...")
            
            bowler_type, stats = self.analyze_bowler_type(name)
            is_ar = self.is_all_rounder(name)
            
            bowler_taxonomy.append({
                'name': name,
                'balls_bowled': balls_bowled,
                'type': bowler_type,
                'all_rounder': is_ar,
                'stats': stats
            })
        
        # Save taxonomy
        taxonomy = {
            'batsmen': batsman_taxonomy,
            'bowlers': bowler_taxonomy,
            'metadata': {
                'total_batsmen_analyzed': len(batsman_taxonomy),
                'total_bowlers_analyzed': len(bowler_taxonomy),
                'classification_method': 'statistical_analysis'
            }
        }
        
        output_path = self.data_path / "player_role_taxonomy.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(taxonomy, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Taxonomy saved to {output_path}")
        
        # Print summary statistics
        self.print_taxonomy_summary(taxonomy)
        
        return taxonomy
    
    def print_taxonomy_summary(self, taxonomy: Dict):
        """Print summary of the taxonomy"""
        
        print("\n" + "=" * 60)
        print("TAXONOMY SUMMARY")
        print("=" * 60 + "\n")
        
        # Batsman role distribution
        batsman_roles = defaultdict(int)
        all_rounder_bats = 0
        
        for player in taxonomy['batsmen']:
            batsman_roles[player['role']] += 1
            if player['all_rounder']:
                all_rounder_bats += 1
        
        print("Batsman Roles:")
        for role, count in sorted(batsman_roles.items(), key=lambda x: x[1], reverse=True):
            print(f"  {role.replace('_', ' ').title():20s}: {count:3d}")
        print(f"  All-rounders (batting): {all_rounder_bats}")
        
        # Bowler type distribution
        bowler_types = defaultdict(int)
        all_rounder_bowls = 0
        
        for player in taxonomy['bowlers']:
            bowler_types[player['type']] += 1
            if player['all_rounder']:
                all_rounder_bowls += 1
        
        print(f"\nBowler Types:")
        for btype, count in sorted(bowler_types.items(), key=lambda x: x[1], reverse=True):
            print(f"  {btype.replace('_', ' ').title():20s}: {count:3d}")
        print(f"  All-rounders (bowling): {all_rounder_bowls}")
        
        # Show example players by role
        print("\n" + "=" * 60)
        print("EXAMPLE PLAYERS BY ROLE")
        print("=" * 60 + "\n")
        
        # Group batsmen by role
        batsmen_by_role = defaultdict(list)
        for player in taxonomy['batsmen']:
            batsmen_by_role[player['role']].append(player['name'])
        
        for role in ['opener', 'top_order', 'middle_order', 'lower_order']:
            if role in batsmen_by_role:
                players = batsmen_by_role[role][:5]  # Top 5
                print(f"{role.replace('_', ' ').title()} Batsmen:")
                for name in players:
                    print(f"  - {name}")
                print()
        
        # Group bowlers by type
        bowlers_by_type = defaultdict(list)
        for player in taxonomy['bowlers']:
            bowlers_by_type[player['type']].append(player['name'])
        
        for btype in ['fast', 'medium', 'spin']:
            if btype in bowlers_by_type:
                players = bowlers_by_type[btype][:5]  # Top 5
                print(f"{btype.title()} Bowlers:")
                for name in players:
                    print(f"  - {name}")
                print()
    
    def create_mapping_template(self, taxonomy: Dict):
        """Create a CSV template for player mapping"""
        
        print("=" * 60)
        print("CREATING PLAYER MAPPING TEMPLATE")
        print("=" * 60 + "\n")
        
        # Create CSV with top players by role
        rows = []
        
        # Add batsmen
        for player in taxonomy['batsmen'][:50]:  # Top 50
            rows.append({
                'category': 'batsman',
                'historical_name': player['name'],
                'role': player['role'],
                'all_rounder': player['all_rounder'],
                'balls_faced': player['balls_faced'],
                'current_player_name': '',  # To be filled
                'notes': ''
            })
        
        # Add bowlers
        for player in taxonomy['bowlers'][:50]:  # Top 50
            rows.append({
                'category': 'bowler',
                'historical_name': player['name'],
                'role': player['type'],
                'all_rounder': player['all_rounder'],
                'balls_bowled': player.get('balls_bowled', 0),
                'current_player_name': '',  # To be filled
                'notes': ''
            })
        
        # Save as CSV
        df = pd.DataFrame(rows)
        output_path = self.data_path / "player_mapping_template.csv"
        df.to_csv(output_path, index=False)
        
        print(f"✓ Template saved to {output_path}")
        print(f"  Contains {len(rows)} top players")
        print(f"\nInstructions:")
        print("  1. Open player_mapping_template.csv")
        print("  2. Fill in 'current_player_name' column with modern players")
        print("  3. Match roles: opener→opener, fast→fast, spin→spin, etc.")
        print("  4. Save the file for use in RAG training")


def main():
    """Main execution"""
    
    taxonomy = PlayerRoleTaxonomy()
    
    # Load data
    taxonomy.load_data()
    
    # Build taxonomy
    player_taxonomy = taxonomy.build_taxonomy()
    
    # Create mapping template
    taxonomy.create_mapping_template(player_taxonomy)
    
    print("\n" + "=" * 60)
    print("PLAYER ROLE TAXONOMY COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
