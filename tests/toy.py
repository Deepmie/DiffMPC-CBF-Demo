import numpy as np
import pandas as pd

def main():
    N  = 50
    b  = 4
    T  = 15
    nx = 3
    env_ids = np.arange(0, b).reshape(1, -1).repeat(N, 0) # (N, b)
    data = np.random.rand(N, b, T+1, nx)

    data = data.transpose(1, 0, 2, 3).reshape(-1, (T+1)*nx) # (b*N, (T+1)*nx)
    env_ids = env_ids.transpose(1, 0).reshape(-1, 1) # (b*N, 1)

    df = pd.DataFrame(np.concatenate([env_ids, data], axis=-1))
    df.to_csv('./tests/ds.xlsx', index=False)


if __name__ == '__main__':
    main()