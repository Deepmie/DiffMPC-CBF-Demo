import pandas as pd
import numpy as np
from glob import glob
import os

# N, nx = 100, 4
# X = np.random.randn(N, nx)          # shape: (N, nx)
# labels = np.random.randint(0, 2, N) # shape: (N,)

# # 构建 DataFrame
# df = pd.DataFrame(X, columns=[f'x{i}' for i in range(nx)])
# df['label'] = labels

# # 保存为 CSV
# df.to_csv('data.xlsx', index=False)

data_path = './tests'
datas = []
for file in glob(os.path.join(data_path, '*.xlsx')):
    print(file)
    datas.append(pd.read_csv(file).to_numpy())

datas = np.concatenate(datas, axis=0)

print(datas.shape)