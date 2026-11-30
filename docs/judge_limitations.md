# LLM Judge Limitations and Best Practices

## Overview

The LLM Judge Grader (`LLMJudgeGrader`) uses a large language model to evaluate agent trajectories. While powerful, this approach has important limitations that users should understand.

## Known Limitations

### 1. **Self-Consistency Bias**
- LLMs tend to be overly lenient when evaluating their own outputs (if using the same model family)
- Even across different models, there's correlation in errors and blind spots
- **Mitigation**: Use a different model family as judge (e.g., judge OpenAI agents with Anthropic model)

### 2. **Positional Bias**
- LLMs may favor options presented first or last in the prompt
- Trajectory format may influence scoring based on presentation order
- **Mitigation**: Use consistent trajectory formatting; consider randomizing presentation

### 3. **Calibration Issues**
- LLMs are not well-calibrated probability estimators
- Scores like "0.7" don't mean "70% chance of success"
- Relative rankings are more reliable than absolute scores
- **Mitigation**: Use comparative evaluation (A vs B) rather than absolute scoring

### 4. **Rubric Interpretation Variability**
- Different LLMs interpret rubric criteria differently
- Same prompt + different model = different scores
- Prompt phrasing significantly affects results
- **Mitigation**: Lock down judge model version; use detailed, explicit rubrics

### 5. **Context Window Limitations**
- Long trajectories may exceed context window
- Truncation loses information about early steps
- **Mitigation**: Summarize trajectories; use sliding window evaluation

### 6. **Cost and Latency**
- Each evaluation requires an LLM call
- Can be expensive for large-scale evaluations
- Adds significant latency to evaluation runs
- **Mitigation**: Use caching (enabled by default); use smaller/cheaper judge models; batch evaluations

### 7. **Non-Deterministic Outputs**
- Even with temperature=0, LLMs can produce slightly different outputs
- Different runs may yield different scores for identical trajectories
- **Mitigation**: Use caching; run multiple evaluations and average; set strict seed

### 8. **Limited Understanding of Tool Semantics**
- Judge may not fully understand sandbox/tool execution semantics
- Cannot verify file system state directly
- Relies on trajectory text representation
- **Mitigation**: Include relevant state snapshots in trajectory; combine with deterministic graders

### 9. **Reward Hacking Susceptibility**
- Agents can learn to produce trajectories that "look good" to the judge
- May not correlate with actual task completion
- **Mitigation**: Combine with deterministic checkers; use trajectory graders; human spot-checks

### 10. **Cultural/Linguistic Bias**
- Judge models trained on predominantly English data
- May penalize non-English reasoning or cultural approaches
- **Mitigation**: Use multilingual judge models; evaluate on diverse tasks

## Best Practices

### Model Selection
- **For production**: Use a different, more capable model as judge (e.g., GPT-4o judging GPT-3.5 agents)
- **For cost-sensitive**: Use smaller models (GPT-4o-mini, Haiku) with detailed rubrics
- **For consistency**: Pin exact model versions (e.g., `gpt-4o-2024-08-06`)

### Rubric Design
- Define 3-5 explicit, measurable criteria
- Provide examples of good/bad for each criterion
- Use numeric scales with clear anchors
- Include "N/A" option where criteria don't apply

### Prompt Engineering
- Include task description, expected output, and constraints
- Show trajectory in consistent, structured format
- Ask for JSON output with specific schema
- Request reasoning before score (improves quality)

### Evaluation Strategy
- **Always combine** LLM judge with deterministic checkers
- Use LLM judge for *qualitative* assessment (reasoning quality, creativity)
- Use deterministic checkers for *functional* correctness
- Cache results to ensure consistency and reduce cost

### Validation
- Run calibration study: have humans grade subset, compare with LLM
- Track judge agreement rates over time
- Monitor for drift as judge model updates

## Recommended Configuration

```python
# Use different model family for judge
judge = create_llm_judge_grader(
    model="claude-3-5-sonnet-20241022",  # Different from agent
    provider="anthropic",
    temperature=0.0,  # Deterministic
    rubric=DETAILED_RUBRIC,
    cache_dir=".judge_cache",  # Enable caching
    judge_model_family="anthropic",  # Explicit family for bias mitigation
)
```

## When NOT to Use LLM Judge

- High-stakes decisions requiring auditability
- Tasks with clear ground truth (use deterministic checkers)
- Real-time evaluation with strict latency requirements
- When cost budget is extremely limited
- When evaluating safety-critical behaviors

## Alternative Approaches

1. **Hybrid Grading**: Deterministic checker (pass/fail) + LLM judge (quality score)
2. **Comparative Evaluation**: Judge ranks multiple trajectories rather than scoring individually
3. **Human-in-the-loop**: Use LLM judge for pre-screening, humans for final decisions
4. **Rule-based + LLM**: Explicit rules for common patterns, LLM for edge cases

## References

- "LLM-as-a-Judge: Best Practices" - Various papers
- "Calibrating LLM Evaluators" - Research on score calibration
- "Reward Hacking in RLHF" - Risks of optimizing for LLM judge scores