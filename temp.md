## Elementwise

cost
$$
f(\tau_t, s_t) = \sum_{i=0}^T l(\tau_t) + \rho_1\sum_{i=0}^{T-m} s_t + \rho_2\sum_{i=0}^{T-m} s_t^2
$$

dynamic
$$
x_0 - c_{x\tau}\tau_0 = 0
$$

$$
F(\tau_t) - c_{x\tau}\tau_{t+1} = 0, \quad t\in [0, T-1]
$$

barrier
$$
-\begin{bmatrix}w_{t, 0} & w_{t, 1} & \cdots & w_{t, m}\end{bmatrix} \begin{bmatrix}b(c_{x\tau}\tau_t) \\ b(c_{x\tau}\tau_{t+1}) \\ \vdots \\ b(c_{x\tau}\tau_{t+m})\end{bmatrix} - s_t \le 0
, \quad t\in [0, T-m]
$$

boundary
$$
u_t - u_{\max} \le 0, \quad t\in [0, T-1]
$$

$$
-u_t + u_{\min} \le 0, \quad t\in [0, T-1]
$$

$$
-s_t \le 0, t \in [0, T-m]
$$

## Matrix

dynamic
$$
\begin{bmatrix}
x_0 \\
F(\tau_0) \\
\vdots \\
F(\tau_{T-1})
\end{bmatrix}
+
\begin{bmatrix}
-c_{x\tau}\tau_0 \\
-c_{x\tau}\tau_1 \\
\vdots \\
-c_{x\tau}\tau_{T-1}
\end{bmatrix}
$$

barrier
$$
-\begin{bmatrix}
w_{0, 0} & \cdots & w_{0, m} & 0 & \cdots & 0 \\
0 & \cdots & w_{1, m-1} & w_{1, m} & \cdots & 0 \\
\vdots & \ddots & \vdots & \vdots & \ddots & \vdots \\
0 & \cdots & 0 & 0 & \cdots & w_{T-m, m} \\
\end{bmatrix}
\begin{bmatrix}
b(c_{x\tau}\tau_0) \\ b(c_{x\tau}\tau_{1}) \\ \vdots \\ b(c_{x\tau}\tau_{T})
\end{bmatrix} - \begin{bmatrix}
s_0 \\ s_1 \\ \vdots \\ s_{T-m}
\end{bmatrix} \le 0
$$

boundary
$$
\begin{bmatrix}c_{u\tau}\tau_0 \\ c_{u\tau}\tau_1 \\ \vdots \\ c_{u\tau}\tau_{T-1}\end{bmatrix} - u_{\max} \le 0
$$

$$
-\begin{bmatrix}c_{u\tau}\tau_0 \\ c_{u\tau}\tau_1 \\ \vdots \\ c_{u\tau}\tau_{T-1}\end{bmatrix} + u_{\min} \le 0
$$

$$
-\begin{bmatrix}s_0 \\ s_1 \\ \vdots \\ s_{T_m}\end{bmatrix} \le 0
$$

## Jacobian

cost
$$
\begin{bmatrix}
l_\tau(\tau_0) & & & & & & & \\
  & \ddots & & & & & & \\
  & & l_\tau(\tau_T) & & & & & \\
  & & & \rho_1+2\rho_2 s_0 & & & & \\
  & & & & \ddots & & & \\
  & & & & & \rho_1+2\rho_2 s_{T-m} & & \\
  & & & & & & \ddots & \\
  & & & & & & & 0 \\
\end{bmatrix}
$$

dynamic
$$
\begin{bmatrix}
-c_{x\tau} & 0 & \cdots & 0\\
F_\tau(\tau_0) & -c_{x\tau} & \cdots & 0\\
\vdots & \vdots & \ddots & \vdots \\
0 & 0 & \cdots & -c_{x\tau}\\
\end{bmatrix}
$$

barrier
$$
-\begin{bmatrix}
w_{0, 0}b_x(c_{x\tau}\tau_0)c_{x\tau} & \cdots & w_{0, m}b_x(c_{x\tau}\tau_m)c_{x\tau} & 0 & \cdots & 0 & 1 & \cdots & 0 \\ 
0 & \cdots & w_{1, m-1}b_x(c_{x\tau}\tau_{m-1})c_{x\tau} & w_{1, m}b_x(c_{x\tau}\tau_m)c_{x\tau} & \cdots & 0 & 0 & \cdots & 0 \\ 
0 & \ddots & \vdots & \cdots & \cdots & \cdots & 0 & \cdots & 0 \\ 
0 & \cdots & 0 & \cdots & \cdots &  w_{T-m, m}b_x(c_{x\tau}\tau_m)c_{x\tau} & 0 & \cdots & 1 \\ 
\end{bmatrix}
$$