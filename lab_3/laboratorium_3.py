# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

df_autos = pd.read_csv('autos.csv', na_values=['?'])

# %%
# Zadanie 1
data = {'X': [10, 15, 10, 20, 15, 30], 'Y': ['A', 'A', 'B', 'B', 'A', 'B']}
df = pd.DataFrame(data)

print(df.groupby('Y')['X'].mean(), '\n')

# %%
# Zadanie 2
print(df['Y'].value_counts(), '\n')
print(df['Y'].value_counts(ascending=False), '\n')

# %%
# Zadanie 3
data_np = np.loadtxt('autos.csv', delimiter=',', dtype=str, skiprows=1)
print(data_np[0], '\n')

print(pd.read_csv('autos.csv').head(1).values, '\n')

'''
Obiekt DataFrame z biblioteki pandas jest znacznie wygodniejszy w reprezentacji danych, ponieważ automatycznie obsługuje nagłówki kolumn, 
domyślnie rozpoznaje różne typy danych i radzi sobie z brakującymi wartościami (NaN). W przypadku numpy.loadtxt dane o różnych typach muszą być wczytane jako jednolity tekst (dtype=str), 
a nagłówek trzeba ręcznie pominąć, co utrudnia dalsze filtrowanie i grupowanie.
'''

# %%
# Zadanie 4
print(df_autos.head(5), '\n')
print(df_autos.columns, '\n')
print(df_autos.dtypes, '\n')
print(df_autos.describe(), '\n')

# %%
# Zadanie 5
print(df_autos.groupby('make')['city-mpg'].mean().sort_values(ascending=False), '\n')

# %%
# Zadanie 6
print(df_autos.groupby('make')['fuel-type'].value_counts().unstack().fillna(0), '\n')

# %%
# Zadanie 7
df_clean_7 = df_autos.dropna(subset=['length', 'city-mpg'])
poly_1 = np.polyfit(df_clean_7['length'], df_clean_7['city-mpg'], 1)

print(poly_1, '\n')
print(np.polyval(poly_1, df_clean_7['length']), '\n')

# %%
# Zadanie 8
# Komentarz: Model 2. stopnia lepiej dopasowuje się do danych, 
# ponieważ zależność między długością a spalaniem jest nieliniowa.
poly_2 = np.polyfit(df_clean_7['length'], df_clean_7['city-mpg'], 2)

print(poly_2, '\n')
print(np.polyval(poly_2, df_clean_7['length']), '\n')

# %%
# Zadanie 9
# Komentarz: Znak ujemny oznacza silną zależność odwrotną (rosnąca długość = mniejsze city-mpg).
corr, p_value = stats.pearsonr(df_clean_7['length'], df_clean_7['city-mpg'])
print(corr, '\n')

# %%
# Zadanie 10
plt.scatter(df_clean_7['length'], df_clean_7['city-mpg'], label='Dane')
x_plot = np.linspace(df_clean_7['length'].min(), df_clean_7['length'].max(), 100)
plt.plot(x_plot, np.polyval(poly_1, x_plot), label='Model 1. st')
plt.plot(x_plot, np.polyval(poly_2, x_plot), label='Model 2. st')
plt.title('length vs city-mpg')
plt.xlabel('length')
plt.ylabel('city-mpg')
plt.legend()
plt.grid()
plt.show()

# %%
# Zadanie 11
length_clean = df_autos['length'].dropna()
kde_11 = stats.gaussian_kde(length_clean)
x_kde = np.linspace(length_clean.min(), length_clean.max(), 100)

plt.hist(length_clean, density=True, bins=20, label='Histogram')
plt.plot(x_kde, kde_11(x_kde), label='KDE')
plt.legend()
plt.show()

# %%
# Zadanie 12
df_clean_12 = df_autos.dropna(subset=['length', 'width'])
fig, ax = plt.subplots(1, 2)

ax[0].hist(df_clean_12['length'])
ax[0].set_title('length')
ax[0].set_xlabel('length')

ax[1].hist(df_clean_12['width'])
ax[1].set_title('width')
ax[1].set_xlabel('width')
plt.show()

# %%
# Zadanie 13
x_13 = df_clean_12['width']
y_13 = df_clean_12['length']

kde_13 = stats.gaussian_kde(np.vstack([x_13, y_13]))

x_lin = np.linspace(x_13.min(), x_13.max(), 100)
y_lin = np.linspace(y_13.min(), y_13.max(), 100)
xi, yi = np.meshgrid(x_lin, y_lin)

zi = kde_13(np.vstack([xi.ravel(), yi.ravel()])).reshape(xi.shape)

plt.plot(x_13, y_13, 'k.', label='Próbki')
plt.contour(xi, yi, zi)
plt.xlabel('width')
plt.ylabel('length')
plt.legend()
plt.show()

# %%
# Zadanie 14
plt.savefig('wykres_13.png')
plt.savefig('wykres_13.pdf')
plt.show()

# %%
# Zadanie 15
# Wyniki odchylenia standardowego się różnią, bo pandas domyślnie używa ddof=1, a numpy ddof=0.
print(df_clean_12['length'].mean(), '\n')
print(np.mean(df_clean_12['length']), '\n')
print(df_clean_12['width'].std(), '\n') # domyslnie ddof=1 (dzieli przez N-1)
print(np.std(df_clean_12['width']), '\n') # domyslnie ddof=0 (dzieli przez N)


