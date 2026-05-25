# %%
# Блок імпорту
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats
from scipy.spatial import ConvexHull
from scipy.cluster import hierarchy

from sklearn import datasets
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import jaccard_score, calinski_harabasz_score

# %%
# Zadanie 1
iris = datasets.load_iris()
X = iris.data
Y = iris.target

print(f"X.shape: {X.shape}")
print(f"features: {iris.feature_names}")
print(f"classes: {np.unique(Y)}")

# %%
# Zadanie 2
linkages = ['single', 'average', 'complete', 'ward']
results_agg = {}

for linkage in linkages:
    agg = AgglomerativeClustering(n_clusters=3, linkage=linkage)
    Y_pred = agg.fit_predict(X)
    results_agg[linkage] = Y_pred
    print(f"Linkage: {linkage}, Unique labels: {np.unique(Y_pred)}")

# Odpowiedz: Metody aglomeracyjne dzialaja hierarchicznie z dolu do gory - poczatkowo kazdy obiekt to osobny klaster, a w kolejnych krokach laczone sa najbardziej podobne klastry. 
# Roznice:
# - single: opiera sie na najmniejszej odleglosci miedzy elementami dwoch klastrow.
# - average: opiera sie na sredniej odleglosci miedzy wszystkimi elementami laczonych klastrow.
# - complete: opiera sie na najwiekszej odleglosci miedzy elementami dwoch klastrow.
# - ward: laczy klastry tak, aby minimalizowac przyrost wariancji wewnatrz nowo powstalego klastra.

# %%
# Zadanie 3
def find_perm(clusters, Y_real, Y_pred):
    perm = []
    for i in range(clusters):
        idx = Y_pred == i
        if np.any(idx):
            new_label = scipy.stats.mode(Y_real[idx], keepdims=True)[0][0]
        else:
            new_label = -1
        perm.append(new_label)
    return [perm[label] for label in Y_pred]

Y_pred_ward = results_agg['ward']
Y_pred_ward_mapped = find_perm(3, Y, Y_pred_ward)

print("Rzeczywiste: ", Y)
print("Zmapowane:   ", np.array(Y_pred_ward_mapped))

# Odpowiedz: Funkcja iteruje po przewidzianych klastrach i dla kazdego przypisuje etykiete rzeczywista, ktora wystepuje w nim najczesciej (wyznaczajac mode).
# Samo porownanie Y_pred == Y_real jest bledne, poniewaz klasteryzacja nienadzorowana losowo dobiera wartosci liczbowe dla klastrow, ktore nie pokrywaja sie bezposrednio z numerami oryginalnych klas.

# %%
# Zadanie 4
jaccard_ward = jaccard_score(Y, Y_pred_ward_mapped, average='macro')
print(f"Jaccard (ward): {jaccard_ward:.4f}")

# Odpowiedz: Indeks Jaccarda to miara podobienstwa okreslajaca stosunek mocy czesci wspolnej zbiorow do mocy ich sumy.
# Przyjmuje wartosci z przedzialu [0, 1]. Wartosc 0 oznacza calkowity brak dopasowania klastrow do rzeczywistych klas, a 1 oznacza idealne pokrycie.

# %%
# Zadanie 5
pca_2d = PCA(n_components=2)
X_reduced_2d = pca_2d.fit_transform(X)

def plot_with_hulls(ax, X_pts, labels, title):
    ax.scatter(X_pts[:, 0], X_pts[:, 1], c=labels, cmap='viridis', s=20)
    for i in np.unique(labels):
        points = X_pts[labels == i]
        if len(points) >= 3:
            hull = ConvexHull(points)
            for simplex in hull.simplices:
                ax.plot(points[simplex, 0], points[simplex, 1], 'k-', lw=1)
    ax.set_title(title)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

plot_with_hulls(axes[0], X_reduced_2d, Y, 'Oryginal')
plot_with_hulls(axes[1], X_reduced_2d, np.array(Y_pred_ward_mapped), 'Rezultat klasteryzacji')

differences = (Y != np.array(Y_pred_ward_mapped)).astype(int)
axes[2].scatter(X_reduced_2d[:, 0], X_reduced_2d[:, 1], c=differences, cmap='RdYlGn_r', s=20)
axes[2].set_title('Roznice')

plt.tight_layout()
plt.show()

# %%
# Zadanie 6
pca_3d = PCA(n_components=3)
X_reduced_3d = pca_3d.fit_transform(X)

fig = plt.figure(figsize=(15, 5))

ax1 = fig.add_subplot(131, projection='3d')
ax1.scatter(X_reduced_3d[:, 0], X_reduced_3d[:, 1], X_reduced_3d[:, 2], c=Y, cmap='viridis')
ax1.set_title('Oryginal')

ax2 = fig.add_subplot(132, projection='3d')
ax2.scatter(X_reduced_3d[:, 0], X_reduced_3d[:, 1], X_reduced_3d[:, 2], c=Y_pred_ward_mapped, cmap='viridis')
ax2.set_title('Rezultat klasteryzacji')

ax3 = fig.add_subplot(133, projection='3d')
ax3.scatter(X_reduced_3d[:, 0], X_reduced_3d[:, 1], X_reduced_3d[:, 2], c=differences, cmap='RdYlGn_r')
ax3.set_title('Roznice')

plt.tight_layout()
plt.show()

# %%
# Zadanie 7
Z = hierarchy.linkage(X, method='ward')

plt.figure(figsize=(10, 5))
hierarchy.dendrogram(Z, truncate_mode='level', p=4)
plt.title('Dendrogram hierarchii polaczen (Iris)')
plt.xlabel('Indeks probki (lub liczba punktow)')
plt.ylabel('Odleglosc')
plt.show()

# Odpowiedz: Os pionowa na dendrogramie przedstawia miare niepodobienstwa (odleglosc) pomiedzy laczonymi grupami.
# Liczbe klastrow odczytuje sie rysujac pozioma linie ciecia na wybranej wysokosci osi y; liczba przecietych pionowych linii na dendrogramie oznacza liczbe wyodrebnionych klastrow.

# %%
# Zadanie 8
kmeans = KMeans(n_clusters=3, random_state=42)
Y_pred_km = kmeans.fit_predict(X)
Y_pred_km_mapped = find_perm(3, Y, Y_pred_km)
jaccard_km = jaccard_score(Y, Y_pred_km_mapped, average='macro')

gmm = GaussianMixture(n_components=3, random_state=42)
Y_pred_gmm = gmm.fit_predict(X)
Y_pred_gmm_mapped = find_perm(3, Y, Y_pred_gmm)
jaccard_gmm = jaccard_score(Y, Y_pred_gmm_mapped, average='macro')

print(f"AgglomerativeClustering (ward): {jaccard_ward:.4f}")
print(f"KMeans (sklearn): {jaccard_km:.4f}")
print(f"GaussianMixture: {jaccard_gmm:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
plot_with_hulls(axes[0], X_reduced_2d, Y, 'Oryginal')
plot_with_hulls(axes[1], X_reduced_2d, np.array(Y_pred_km_mapped), 'KMeans - klasteryzacja')
differences_km = (Y != np.array(Y_pred_km_mapped)).astype(int)
axes[2].scatter(X_reduced_2d[:, 0], X_reduced_2d[:, 1], c=differences_km, cmap='RdYlGn_r', s=20)
axes[2].set_title('Roznice (KMeans)')
plt.show()


