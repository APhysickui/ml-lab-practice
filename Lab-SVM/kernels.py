import numpy as np


class Base_kernel():
    
    def __init__(self):
        pass
    
    def __call__(self, x1, x2):
        """
        Base kernel function.

        Arguments:
            x1 : np.ndarray, shape (n1, d) - First input data array.
            x2 : np.ndarray, shape (n2, d) - Second input data array.
            
        Returns:
            y : np.ndarray, shape (n1, n2), where y[i, j] = kernel(x1[i], x2[j]).
        """
        pass


class Linear_kernel(Base_kernel):
    
    def __init__(self):
        super().__init__()
    
    def __call__(self, x1, x2):
        # TODO: Implement the linear kernel function
        x1 = np.atleast_2d(x1)   # (d,) → (1,d);已是二维则不变
        x2 = np.atleast_2d(x2)
        y = x1 @ x2.T
        return y
    
    
class Polynomial_kernel(Base_kernel):
        
    def __init__(self, degree, c):
        super().__init__()
        self.degree = degree
        self.c = c
        
    def __call__(self, x1, x2):
        # TODO: Implement the polynomial kernel function
        x1 = np.atleast_2d(x1)   # (d,) → (1,d);已是二维则不变
        x2 = np.atleast_2d(x2)
        y = (x1 @ x2.T + self.c) ** self.degree  
        return y

class RBF_kernel(Base_kernel):
    
    def __init__(self, sigma):
        super().__init__()
        self.sigma = sigma 
        
        
    def __call__(self, x1, x2):
        # TODO: Implement the RBF kernel function
        x1 = np.atleast_2d(x1)   # (d,) → (1,d);已是二维则不变
        x2 = np.atleast_2d(x2)
        #向量化算 ‖a−b‖²(不用 for 循环):用恒等式 ‖a−b‖² = ‖a‖² + ‖b‖² − 2·aᵀb
        # 每一行的平方和: (n1,) / (n2,)
        x1_sq = (x1 ** 2).sum(axis=1)[:, None]  # (n1,1)
        x2_sq = (x2 ** 2).sum(axis=1)[None, :]   # (1,n2)

        # 广播成 (n1,n2) 的距离平方矩阵
        d2 = x1_sq + x2_sq - 2 * (x1 @ x2.T)
 
        y = np.exp(-d2 / (2 * self.sigma ** 2)) 
        return y