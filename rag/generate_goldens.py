"""
Generate synthetic goldens for RAG evaluation using DeepEval's Synthesizer.
This creates typical questions users would ask when using a multi-document RAG system.
"""

from deepeval.synthesizer import Synthesizer
from deepeval.dataset import EvaluationDataset

# Create synthesizer with basic configuration
synthesizer = Synthesizer(
    model="gpt-4o-mini",  # Using a cost-effective model for generation
    async_mode=True,
    max_concurrent=5,
    cost_tracking=True
)

# Generate goldens from scratch since we don't have documents yet
print("Generating 30 synthetic goldens for RAG evaluation...")
goldens = synthesizer.generate_goldens_from_scratch(
    num_goldens=30,
    include_expected_output=True
)

# Create dataset and save it
dataset = EvaluationDataset(goldens=goldens)
dataset.save_as(
    file_type='json',
    directory='./tests/evals',
    file_name='.dataset'
)

print(f"✅ Generated {len(goldens)} goldens and saved to tests/evals/.dataset.json")
print("Sample golden:")
print(f"  Input: {goldens[0].input}")
print(f"  Expected Output: {goldens[0].expected_output}")
