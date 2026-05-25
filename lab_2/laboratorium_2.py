import numpy as np
import pandas as pd

#Zadanie podstawowe 1
dates = pd.date_range('20200301', periods=5)
df = pd.DataFrame(np.random.randn(5, 3), index=dates, columns=list("ABC"))
print(df,'\n')

print(df.dtypes)

#Zadanie 2
df = pd.DataFrame(np.random.randn(20, 3), columns=list("ABC"))
df.index.name = 'id'

print(df.head(3),'\n')
print(df.tail(3),'\n')
print(df.index.name,'\n')
print(df.columns,'\n')
print(df.values,'\n')
print(df.sample(5),'\n')

# Zadanie 3
print(df['A']) 
print(df[['A', 'B']]) 
print(df[['A', 'B']].values) 

# Zadanie 4
print(df.iloc[:3, :2]) 
print(df.iloc[5]) 
print(df.iloc[[0, 5, 6, 7], [1, 2]]) 

# Zadanie 5
print(df.describe()) 
print(df > 0) 
df2 = df[df > 0] 
print(df2)
print(df['A'][df['A'] > 0]) 

# Zadanie 6
print(df.mean())
print(df.mean(axis=1))

# Zadanie 7
df_a = pd.DataFrame(np.random.randn(5, 3), columns=list("ABC"))
df_b = pd.DataFrame(np.random.randn(5, 3), columns=list("ABC"))
df_concat = pd.concat([df_a, df_b])
print(df_concat)
print(df_concat.T) 

# Zadanie 8
print(df.sort_index(ascending=False)) 
print(df.sort_values(by='B')) 

# Zadanie 9
data = {'Day': ['Mon','Mon','Tue','Tue'], 'Fruit': ['Apple','Banana','Apple','Banana'], 'Sales': [10, 12, 9, 7]}
df_sales = pd.DataFrame(data)
print(df_sales.groupby('Day')['Sales'].sum())
print(df_sales.groupby(['Day', 'Fruit'])['Sales'].sum())

# Zadanie 10
df['B'] = 1 
print(df, '\nB\n')

df.iloc[1, 2] = 10 
print(df,'\niloc[1, 2] = 10\n')

df[df < 0] = -df 
print(df,'\n[df < 0] = -df\n')

#Zaddanie 3 podsumowujace

# Zadanie 11
df = pd.DataFrame(np.random.randn(100, 4), columns=list("ABCD"))
f_df = df[(df['A'] > 0) & (df['B'] < 0)]

print(f_df, '\n')
print(f_df.mean(), '\n')

# Zadanie 12
products = pd.DataFrame({'ProductID': [1, 2, 3], 'Name': ['A', 'B', 'C']})
sales = pd.DataFrame({'ProductID': [1, 2, 4], 'Sales': [100, 200, 300]})

print(pd.merge(products, sales, on='ProductID'), '\n')
print(pd.merge(products, sales, on='ProductID', how='inner'), '\n')
print(pd.merge(products, sales, on='ProductID', how='left'), '\n')
print(pd.merge(products, sales, on='ProductID', how='right'), '\n')

# Zadanie 13
data_sales = {'Day': ['Mon','Mon','Tue','Tue'], 'Product': ['Apple','Banana','Apple','Banana'], 'Sales': [10, 15, 20, 5]}
df_pivot = pd.DataFrame(data_sales)

print(pd.pivot_table(df_pivot, values='Sales', index='Product', columns='Day', aggfunc='sum'), '\n')
print(pd.pivot_table(df_pivot, values='Sales', index='Product', columns='Day', aggfunc='mean'), '\n')

# Zadanie 14
df = pd.DataFrame(np.random.randn(5, 3), columns=list("ABC"))
df.index.name = 'id'

df.index.name = 'new_id'
print(df, '\n')

df = df.set_index('A')
print(df, '\n')

df = df.reset_index()
print(df, '\n')

# Zadanie 15
df = pd.DataFrame(np.random.randn(5, 3), columns=list("ABC"))

df['Sum_A_B'] = df['A'] + df['B']
df['Mean_A_B_C'] = df[['A', 'B', 'C']].mean(axis=1)

for col in ['A', 'B', 'C']:
    df[f'{col}_norm'] = (df[col] - df[col].mean()) / df[col].std()

print(df, '\n')