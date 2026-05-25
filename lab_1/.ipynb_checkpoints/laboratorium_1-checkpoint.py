import numpy as np
import random as rng

#Zadanie Tablice
a = np.array([1,2,3,4,5,6,7])
b = np.array([[1,2,3,4,5], [6,7,8,9,10]]).transpose()
print(b)

a = np.arange(100)
print(a)

a = np.linspace(0, 2, num = 10)
print(a)

a = np.arange(0, 105, 5)
print(a)


#Zadanie Liczby losowe
a = np.round(np.random.normal(size=20), 2)
print(a)

rng_gen = np.random.default_rng()
a = rng_gen.integers(1, 1000, 100)
print(a)

zeros = np.zeros((3, 2))
print(zeros)

ones = np.ones((3, 2))
print(ones)

a = np.random.randint(0, 100, size=(5, 5), dtype=np.int32)
print(a)

a = np.random.uniform(0, 10, 10)
print(a)

b = a.astype(int)
print(b)

c = np.round(a).astype(int)
print(c)


#Zadanie Selekcja danych
b = np.array([[1,2,3,4,5], [6,7,8,9,10]], dtype=np.int32)
print(b.ndim)

print(b.size)

print(b[0, 1], b[0, 3])

print(b[0, :])

print(b[:, 0])

a = np.random.randint(0, 100, size=(20, 7))
print(a[:, :4])


#Zadanie Dzialania matematyczne i logiczne
a = np.random.randint(1, 11, size=(3, 3))
b = np.random.randint(1, 11, size=(3, 3))

print(a + b)
print(np.add(a, b))

print(a - b)
print(np.subtract(a, b))

print(a * b)
print(np.multiply(a, b))
print(np.dot(a, b))
print(np.matmul(a, b))

print(a / b)
print(np.divide(a, b))

print(a ** b)
print(np.power(a, b))

print(a >= 4)

print((a >= 1) & (a <= 4))

print(np.trace(b))


#Zadanie Dane statystyczne
print(np.sum(b))
print(np.min(b))
print(np.max(b))
print(np.std(b))

print(np.mean(b, axis=1))

print(np.mean(b, axis=0))


#Zadanie Rzutowanie wymiarow
a = np.arange(50)
b = a.reshape(10, 5)
print(b)

c = np.resize(a, (10, 5))
print(c)

print(b.ravel())

a = np.arange(5)
b = np.arange(4)
c = a[:, np.newaxis] + b
print(c)

#Zadanie Sortowanie danych
a = np.random.randint(0, 100, [5, 5])
print(np.sort(a, axis=1))

print(np.sort(a, axis=0)[::-1])

b = np.array([(1, 'MZ', 'mazowieckie'),
              (2, 'ZP', 'zachodniopomorskie'),
              (3, 'ML', 'małopolskie')])

print(b[b[:, 1].argsort()])

print(b[b[:, 1] == 'ZP', 2][0])


#Zadania podsumowujace

# Zadanie 1
a = np.random.randint(0, 101, (10, 5))
print(np.trace(a))
print(np.diag(a))

# Zadanie 2
a = np.random.randn(5, 5)
b = np.random.randn(5, 5)
print(a * b)

# Zadanie 3
a = np.random.randint(1, 100, 20).reshape(4, 5)
b = np.random.randint(1, 100, 20).reshape(4, 5)
print(a + b)

# Zadanie 4
a = np.random.randint(0, 100, (4, 5))
b = np.random.randint(0, 100, (5, 4))
print(a + b.T)

# Zadanie 5
print(a[:, 2] * a[:, 3])

# Zadanie 6
a = np.random.normal(size=(3, 3))
b = np.random.uniform(size=(3, 3))

print(np.mean(a))
print(np.std(a))
print(np.var(a))
print(np.sum(a))
print(np.min(a))
print(np.max(a))

print(np.mean(b))
print(np.std(b))
print(np.var(b))
print(np.sum(b))
print(np.min(b))
print(np.max(b))

# Zadanie 7
a = np.random.randint(1, 10, (3, 3))
b = np.random.randint(1, 10, (3, 3))
print(a * b)
print(np.dot(a, b))

# Zadanie 8
a = np.random.randint(0, 100, (10, 10))
b = np.lib.stride_tricks.as_strided(a, shape=(3, 5), strides=a.strides)
print(b)

# Zadanie 9
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(np.vstack((a, b)))
print(np.stack((a, b)))

# Zadanie 10
a = np.random.randint(0, 100, (4, 4))
b = np.lib.stride_tricks.as_strided(a, shape=(2, 2, 2, 2), strides=(a.strides[0]*2, a.strides[1]*2, a.strides[0], a.strides[1]))
print(b.max(axis=(2, 3)))