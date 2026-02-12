"""
Prompt Templates for Cricket Commentary RAG System
"""

def create_context_text(record):
    """Convert enriched features into searchable context text"""
    
    # Extract key information
    match_ctx = record['match_context']
    batsman = record['batsman']
    bowler = record['bowler']
    delivery = record['delivery']
    phase = record.get('match_phase', {})
    pressure = record.get('pressure', {})
    tags = record.get('contextual_tags', [])
    
    # Build context string
    context_parts = []
    
    # Match situation
    context_parts.append(f"{match_ctx['format']} match")
    context_parts.append(f"{match_ctx['batting_team']} vs {match_ctx['bowling_team']}")
    context_parts.append(f"Score: {match_ctx['score']}")
    context_parts.append(f"Over {match_ctx['over']}")
    
    # Phase
    if 'phase' in phase:
        context_parts.append(f"Phase: {phase['phase']}")
    
    # Players
    context_parts.append(f"Batsman: {batsman['name']} ({batsman['runs']} runs, {batsman['balls_faced']} balls, SR {batsman['strike_rate']:.1f})")
    context_parts.append(f"Bowler: {bowler['name']} ({bowler['overs']} overs, {bowler['wickets']}-{bowler['runs']}, Eco {bowler['economy']:.2f})")
    
    # Delivery outcome
    context_parts.append(f"Delivery: {delivery['outcome']}, {delivery['runs']} runs")
    
    # Pressure
    if 'overall_pressure' in pressure:
        pressure_level = "high" if pressure['overall_pressure'] > 0.6 else "low" if pressure['overall_pressure'] < 0.4 else "medium"
        context_parts.append(f"Pressure: {pressure_level}")
    
    # Tags
    if tags:
        context_parts.append(f"Tags: {', '.join(tags[:5])}")  # Top 5 tags
    
    return " | ".join(context_parts)


def build_rag_prompt(current_ball, retrieved_examples, use_player_names=True):
    """Build RAG prompt with retrieved context"""
    
    # Extract current ball info
    match_ctx = current_ball['match_context']
    batsman = current_ball['batsman']
    bowler = current_ball['bowler']
    delivery = current_ball['delivery']
    phase = current_ball.get('match_phase', {})
    pressure = current_ball.get('pressure', {})
    recent_form = current_ball.get('recent_form', {})
    matchup = current_ball.get('matchup', {})
    tags = current_ball.get('contextual_tags', [])
    
    # Build prompt
    prompt = "You are an expert cricket commentator. Generate unique, engaging ball-by-ball commentary.\n\n"
    
    # System instructions
    prompt += "INSTRUCTIONS:\n"
    prompt += "- Generate vivid, natural commentary that captures the moment\n"
    prompt += "- Use cricket terminology appropriately\n"
    prompt += "- Reflect the match situation and pressure\n"
    prompt += "- Be unique - do NOT copy the examples verbatim\n"
    prompt += "- Length: 1-2 sentences (20-40 words)\n\n"
    
    # Context from retrieved examples
    if retrieved_examples:
        prompt += "SIMILAR SITUATIONS (for inspiration):\n"
        for i, example in enumerate(retrieved_examples[:3], 1):
            ex_ctx = example['match_context']
            ex_delivery = example['delivery']
            ex_commentary = example['output']['commentary']
            prompt += f"{i}. {ex_ctx['format']}, {ex_delivery['outcome']} ({ex_delivery['runs']} runs): \"{ex_commentary}\"\n"
        prompt += "\n"
    
    # Current match context
    prompt += "CURRENT MATCH:\n"
    prompt += f"Format: {match_ctx['format']}\n"
    prompt += f"Teams: {match_ctx['batting_team']} vs {match_ctx['bowling_team']}\n"
    prompt += f"Score: {match_ctx['score']} after {match_ctx['over']} overs\n"
    
    if 'phase' in phase:
        prompt += f"Phase: {phase['phase']}"
        if phase.get('new_batsman'):
            prompt += " (new batsman)"
        if phase.get('tail_batting'):
            prompt += " (tail batting)"
        prompt += "\n"
    
    if 'overall_pressure' in pressure:
        pressure_level = "High" if pressure['overall_pressure'] > 0.6 else "Low" if pressure['overall_pressure'] < 0.4 else "Medium"
        prompt += f"Pressure: {pressure_level} ({pressure['overall_pressure']:.2f})\n"
    
    prompt += "\n"
    
    # Current delivery details
    prompt += "THIS DELIVERY:\n"
    prompt += f"Bowler: {bowler['name']} - {bowler['overs']} overs, {bowler['wickets']}-{bowler['runs']} (Economy: {bowler['economy']:.2f})\n"
    prompt += f"Batsman: {batsman['name']} - {batsman['runs']} runs off {batsman['balls_faced']} balls (SR: {batsman['strike_rate']:.1f})\n"
    
    # Recent form
    if recent_form.get('last_n_balls', 0) > 0:
        prompt += f"Recent form: {recent_form['runs_last_n']} runs in last {recent_form['last_n_balls']} balls"
        if recent_form['boundaries_last_n'] > 0:
            prompt += f", {recent_form['boundaries_last_n']} boundaries"
        if recent_form['dot_balls_last_n'] >= 4:
            prompt += f", {recent_form['dot_balls_last_n']} dot balls"
        prompt += "\n"
    
    # Matchup stats
    if matchup.get('balls_faced_vs_bowler', 0) > 10:
        prompt += f"Head-to-head: {matchup['balls_faced_vs_bowler']} balls, {matchup['runs_vs_bowler']} runs"
        if matchup['dismissals_vs_bowler'] > 0:
            prompt += f", {matchup['dismissals_vs_bowler']} dismissals"
        prompt += "\n"
    
    # Delivery outcome
    prompt += f"\nOUTCOME: {delivery['outcome']} - {delivery['runs']} run(s)"
    if delivery['dismissal']:
        prompt += f" (WICKET: {delivery['dismissal_type']})"
    prompt += "\n"
    
    # Tags for context
    if tags:
        prompt += f"Tags: {', '.join(tags)}\n"
    
    prompt += "\nGenerate commentary for this delivery:"
    
    return prompt


def build_simple_prompt(current_ball):
    """Build simpler prompt without retrieval (for testing)"""
    
    batsman = current_ball['batsman']
    bowler = current_ball['bowler']
    delivery = current_ball['delivery']
    match_ctx = current_ball['match_context']
    
    prompt = f"""Generate cricket commentary for this delivery:

Bowler: {bowler['name']}
Batsman: {batsman['name']}
Match: {match_ctx['format']}, Score: {match_ctx['score']}
Outcome: {delivery['outcome']}, {delivery['runs']} run(s)

Commentary:"""
    
    return prompt
