# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import pandas as pd

# %%
# Zadanie 1
def freq(x, prob=True):
    if sp.issparse(x):
        x = x.toarray().flatten()
        
    values, counts = np.unique(x, return_counts=True)
    if prob:
        return values, counts / len(x)
    return values, counts

x_test = [1, 1, 2, 3, 3, 3]
v, p = freq(x_test)
print(f"Wartosci: {v}")
print(f"Prawdopodobienstwa: {p}")

# %%
# Zadanie 2
def freq2(x, y, prob=True):
    if sp.issparse(x): x = x.toarray().flatten()
    if sp.issparse(y): y = y.toarray().flatten()
    
    pary = list(zip(x, y))
    values, counts = np.unique(pary, axis=0, return_counts=True)
    
    if prob:
        return values, counts / len(x)
    return values, counts

v2, c2 = freq2([0, 0, 1, 1], [1, 1, 0, 1], prob=False)
for val, count in zip(v2, c2):
    print(f"{val}: {count}")

# %%
# Zadanie 3
def entropy(x):
    _, probs = freq(x, prob=True)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

print(f"Entropy [1,1,1,1]: {entropy([1, 1, 1, 1])}")
print(f"Entropy [0,1]: {entropy([0, 1])}")

# %%
# Zadanie 4
def infogain(x, y):
    h_x = entropy(x)
    h_y = entropy(y)
    
    if sp.issparse(x): x = x.toarray().flatten()
    if sp.issparse(y): y = y.toarray().flatten()
    pary = [f"{a}_{b}" for a, b in zip(x, y)]
    h_xy = entropy(pary)
    
    return h_x + h_y - h_xy

test = [1, 2, 1, 2]
print(f"Infogain(x, x): {infogain(test, test)}")

# %%
# Zadanie 5

df = pd.read_csv('zoo.csv')
print(df.head())
print(df.columns)
target = 'type'

# %%
# Zadanie 6
results = []
ignore = ['type', 'animal_name']

for col in df.columns:
    if col not in ignore:
        ig = infogain(df[col], df[target])
        results.append((col, ig))

results.sort(key=lambda x: x[1], reverse=True)

for name, score in results:
    print(f"{name}: {score:.2f}")

# %%
# Zadanie 7
top = results[:10]
names = [x[0] for x in top]
values = [x[1] for x in top]

plt.figure(figsize=(10, 6))
plt.bar(names, values)
plt.title('Ranking 10 najwazniejszych cech')
plt.show()

# %%
# Zadanie 8

X_sparse = sp.csr_matrix([[1, 0, 3], [0, 2, 0], [2, 0, 0]])

print(freq(X_sparse[0]))
print(freq2(X_sparse[0], X_sparse[1]))
print(freq2(X_sparse[:, 0], X_sparse[:, 1]))


