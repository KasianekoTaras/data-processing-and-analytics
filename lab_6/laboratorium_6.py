# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.decomposition import PCA

# %%
# Zadanie 1
def wiPCA(X, n_components):
    mean_vector = np.mean(X, axis=0)
    X_centered = X - mean_vector
    
    cov_matrix = np.cov(X_centered, rowvar=False)
    
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    eigenvectors_subset = eigenvectors[:, :n_components]
    X_reduced = np.dot(X_centered, eigenvectors_subset)
    
    return X_reduced, eigenvectors_subset, eigenvalues, mean_vector

# %%
# Zadanie 2
np.random.seed(42)
A = np.random.randn(2, 2)
X = np.random.randn(200, 2) @ A

plt.figure(figsize=(4, 4))
plt.scatter(X[:, 0], X[:, 1], alpha=0.5)
plt.show()

# %%
# Zadanie 3
X_red, eig_vec, eig_val, mean_v = wiPCA(X, 1)

plt.figure(figsize=(4, 4))
plt.scatter(X[:, 0], X[:, 1], alpha=0.5)

v1 = eig_vec[:, 0] * np.sqrt(eig_val[0])
plt.quiver(mean_v[0], mean_v[1], v1[0], v1[1], angles='xy', scale_units='xy', scale=1, color='black')

X_projected = np.dot(X_red, eig_vec.T) + mean_v
plt.scatter(X_projected[:, 0], X_projected[:, 1], color='red', alpha=0.5)

plt.axis('equal')
plt.show()

# %%
# Zadanie 4
iris = datasets.load_iris()
X_iris = iris.data
y_iris = iris.target

print(X_iris.shape, iris.feature_names, iris.target_names)

# %%
# Zadanie 5
X_iris_red, _, _, _ = wiPCA(X_iris, 2)

plt.figure(figsize=(8, 6))
for i, name in enumerate(iris.target_names):
    plt.scatter(X_iris_red[y_iris == i, 0], X_iris_red[y_iris == i, 1], label=name)

plt.legend()
plt.show()

# %%
# Zadanie 6
digits = datasets.load_digits()
X_digits = digits.data
y_digits = digits.target

X_digits_red, _, eig_val_digits, _ = wiPCA(X_digits, 2)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_digits_red[:, 0], X_digits_red[:, 1], c=y_digits, cmap='tab10', alpha=0.6)
plt.colorbar(scatter)
plt.xlabel('skladowa 1')
plt.ylabel('skladowa 2')
plt.show()

# %%
# Zadanie 7
explained_variance_ratio = eig_val_digits / np.sum(eig_val_digits)
cumulative_variance = np.cumsum(explained_variance_ratio)

plt.figure()
plt.plot(cumulative_variance)
plt.xlabel('numer skladowej')
plt.ylabel('skumulowana wariancja')
plt.show()

n_90 = np.argmax(cumulative_variance >= 0.9) + 1
print(n_90)

# %%
# Zadanie 8
pca_sk = PCA(n_components=2)
X_sk = pca_sk.fit_transform(X_iris)
X_wi, _, _, _ = wiPCA(X_iris, 2)

print(np.allclose(np.abs(X_wi), np.abs(X_sk), atol=1e-6))


