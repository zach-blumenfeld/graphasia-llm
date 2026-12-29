Graphasia an interesting potential advantage over conventional retrieval.

- No additional prompt tokens.
- No external embedding model.
- No separate retrieval pipeline.
- No additional training.
- Dynamic concept selection during generation.

# Graphasia

Graphasia investigates whether a frozen language model can use a knowledge graph to express domain concepts more precisely. The model encodes graph nodes in advance. During generation, its current hidden state determines which concepts contribute to a steering vector.

The advantages above describe the proposed inference path. Graph encoding, storage and per-token computation still have costs. Whether steering improves factual accuracy is an open research question.
