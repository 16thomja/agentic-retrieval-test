# Setup:
Install:
* [marker-pdf](https://github.com/datalab-to/marker?tab=readme-ov-file#installation) (requires PyTorch)
* [openai-agents-python](https://github.com/openai/openai-agents-python?tab=readme-ov-file#get-started)

`export OPENAI_API_KEY=`

# Parsing:
Put PDF docs in `raw_docs/`

Run marker on the docs: `python batch_marker.py`

Index the marker output in a DB: `python db_core.py`

# Retrieval:
Ask the agent a question about the docs: `python run_agent.py --q "How do I edit the schedule on my thermostat?"`

View the agent actions in `logs/`