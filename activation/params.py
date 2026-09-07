# the parameters used by the activation retriever (condition E).

# ACT-R base-level decay and activation noise
D_BASE = 0.5
NOISE_SIGMA = 1.2

# Total context weight
W_TOTAL = 11.0

# Weights for utterance similarity and speaker context
W = {"utterance": 8.3877, "speaker": 2.6123}
# Derived primary values: sigma_u=0.1469, sigma_s=0.4716

# Activation threshold
TAU = 1.817

# Prevents division by zero for same-session presentations
MIN_ELAPSED = 0.1

# Controls how salience affects decay
LAMBDA = 0.5

# Similarity measure used by Condition E
SIMILARITY = "cosine"