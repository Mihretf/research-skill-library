# import numpy as np
# rng = np.random.default_rng(0)

# # A tiny crowd: 4 people, 3 measurements each
# X = rng.standard_normal((4, 3)).round(1)
# print("1. The crowd (random noise):\n", X)

# # The disguise recipe: one number per column
# u = rng.standard_normal(3)
# print("\n2. Raw recipe u:", u.round(2), " size:", np.linalg.norm(u).round(2))

# u = u / np.linalg.norm(u)
# print("3. Shrunk recipe u:", u.round(2), " size:", np.linalg.norm(u).round(2))

# # Secretly pick 2 people
# idx = rng.choice(4, size=2, replace=False)
# print("\n4. Chosen people (rows):", idx)

# # Give them the disguise at strength 5
# X[idx] += 5 * u
# print("\n5. Crowd after disguise:\n", X.round(1))

# labels = np.zeros(4, dtype=int)
# labels[idx] = 1
# print("\n6. Answer key:", labels)


from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores

for s in [3, 5, 6, 7, 10]:
    X, labels = make_data(strength=s, seed=0)
    scores, k = svd_scores(X)
    top20 = scores.argsort()[-20:]
    print("strength", s, " k =", k, " caught:", labels[top20].sum(), "/ 20")