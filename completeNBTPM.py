import numpy as np
import numpy.random as rnd
import math
import pandas as pd

def createKey(n: int, Q: float):
  AliceKey = rnd.randint(0,2,size = (n))
  error_line = np.array([1 if rnd.random() < Q else 0 for i in range(n)])
  BobKey = AliceKey^error_line
  return AliceKey, BobKey

def decimal_list_to_binary_string(decimal_list, rangeBits):
  binary_string = ""
  torture = 0
  for k in range(0, rangeBits):
    torture += 2**k
  torture = torture // 2
  torture+=1
  for number in decimal_list:
    number += torture
    binary_representation = bin(number)
    binary_representation = binary_representation[2:]
    if(len(binary_representation) < rangeBits):
      p = ''
      p += '0' * (rangeBits - len(binary_representation))
      p += binary_representation
      binary_representation = p
    binary_string += binary_representation
  return binary_string


def list_to_matrix(input_list, n, k):
  if len(input_list) < k * n:
    while(len(input_list) != k * n):
      input_list.append(0)
  matrix = np.array(input_list).reshape(n, k)
  return matrix

class TreeParityMachine:
    def __init__(self, N, K, L, weights):
      self.N = N
      self.K = K
      self.L = L
      self.weights = weights

    def update(self, X, tau_Partner):
      tau = self.tau
      sigma = self.sigma
      weights = self.weights
      L = self.L
      if (tau == tau_Partner):
        self.hebbian(weights, X, sigma, tau, tau_Partner, L)

    def compute_output(self,X):
      X = X.reshape([self.N, self.K])
      sigma = np.where(np.sum(X * self.weights, axis=1) > 0, 1, -1)
      tau = np.prod(sigma)
      self.X = X
      self.sigma = sigma
      self.tau = tau
      return tau

    def theta(self, t1, t2):
	    return 1 if t1 == t2 else 0

    def hebbian(self,weights, X, sigma, tau_A, tau_B, l):
      n, k = weights.shape
      for (i, j), _ in np.ndenumerate(weights):
        weights[i, j] += X[i, j] * tau_A * self.theta(sigma[i], tau_A) * self.theta(tau_A, tau_B)
        weights[i, j] = np.clip(weights[i, j] , -l, l-1)

def binary_to_decimal(binary_array, rangeBits):
  weightList = []
  minus = 0
  for k in range(0, rangeBits):
    minus+= 2**k
  minus = minus // 2
  minus+=1
  for i in range(0, len(binary_array), rangeBits):
    torture = ''
    for j in range(0, rangeBits):
      torture += str(binary_array[i+j])
    a = int(torture, 2)
    a -= minus
    weightList.append(a)
  return weightList

def decimal_to_binary_array(decimal_number):
  if decimal_number == 0:
    return [0]
  binary_array = []
  while decimal_number != 0:
    binary_array.insert(0, decimal_number % 2)
    decimal_number //= 2
  while len(binary_array) < n:
    binary_array.insert(0, 0)
  return binary_array

def compute_polynomial_P(weights, k_i=None, k_j=None):
    W = np.asarray(weights, dtype=int)
    N_loc, K_loc = W.shape
    if k_j is None:
        k_j = list(range(1, K_loc+1))
    if k_i is None:
        k_i = list(range(1, N_loc+1))
    if len(k_j) != K_loc or len(k_i) != N_loc:
        raise ValueError("k_i/k_j должны совпадать с N, K")
    P = 0
    for ii in range(N_loc):
        inner_sum = 0
        for jj in range(K_loc):
            exp_j = 2 * int(k_j[jj]) + 1
            inner_sum += int(pow(int(W[ii, jj]), exp_j))
        exp_i = 2 * int(k_i[ii]) + 1
        P += int(pow(inner_sum, exp_i))
    return P

def sync_withoutAlgCheck_risingQBER(n, Bits, N, K, M):
    L = 2**Bits
    L = L // 2
    resultsQ = []
    iter_sum = 1000
    iiii = 0
    for Q in np.arange(0.005, 0.151, 0.005):
        results = [0,0,0,0] #Отказы(FER), среднее количество раундов, среднее количество итераций, уменьшение ключа (разглашенная информация)

        for i in range(iter_sum):
            keySlice_A, keySlice_B = createKey(n,Q)
            weights_A = binary_to_decimal(keySlice_A, Bits)
            weights_B = binary_to_decimal(keySlice_B, Bits)
            arrayWeights_A = weights_A
            arrayWeights_B = weights_B
            arrayWeights_A = list_to_matrix(arrayWeights_A, N, K)
            arrayWeights_B = list_to_matrix(arrayWeights_B, N, K)
            TPM_A = TreeParityMachine(N, K, L, arrayWeights_A)
            TPM_B = TreeParityMachine(N, K, L, arrayWeights_B)
            iter = 0
            iterations = 0
            max_iterations = 1000
            sum_matches = 0
            while(iter < max_iterations):
                iter += 1
                iterations +=1
                vals = np.r_[np.arange(-M, 0), np.arange(1, M+1)]
                X = np.random.choice(vals, size=(N, K))
                out_A = TPM_A.compute_output(X)
                out_B = TPM_B.compute_output(X)
                
                if(out_A == out_B):
                    sum_matches+=1
                    TPM_A.update(X, out_B)
                    TPM_B.update(X, out_A)
                if(np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                    results[1] += sum_matches
                    results[2] += iterations
                    results[3] += math.log(2**iterations, 2*L)
                    break
                if(iter == max_iterations):
                    results[0]+=1

        
        if(results[0] != iter_sum):
            results[1] /= (iter_sum - results[0])
            results[2] /= (iter_sum - results[0])
            results[3] /= (iter_sum - results[0]) #Уменьшение ключа (разглашенная информация)
        
        else:
            results[2] = 0
        results[0] /= iter_sum #FER
    
        resultsQ.append(results)
        print(iiii, resultsQ[iiii])
        iiii+=1

    df = pd.DataFrame(resultsQ)
    df.to_excel('resultsQwithoutAlgCheckHEBB.xlsx', index=False, header=False)


def sync_withoutAlgCheck_risingL(N, K, Q):
    resultsZ = []
    iter_sum = 1000
    iiii=0
    for Bits in range(1, 10):
        n = Bits*K*N
        L = 2**Bits
        L = L // 2
        M = L
        results = [0,0,0,0] #Отказы(FER), среднее количество раундов, среднее количество итераций, уменьшение ключа (разглашенная информация)
        for i in range(iter_sum):
            keySlice_A, keySlice_B = createKey(n,Q)
            weights_A = binary_to_decimal(keySlice_A, Bits)
            weights_B = binary_to_decimal(keySlice_B, Bits)
            arrayWeights_A = weights_A
            arrayWeights_B = weights_B
            arrayWeights_A = list_to_matrix(arrayWeights_A, N, K)
            arrayWeights_B = list_to_matrix(arrayWeights_B, N, K)
            TPM_A = TreeParityMachine(N, K, L, arrayWeights_A)
            TPM_B = TreeParityMachine(N, K, L, arrayWeights_B)
            iter = 0
            iterations = 0
            max_iterations = 1000
            sum_matches = 0
            while(iter < max_iterations):
                iter += 1
                iterations +=1
                vals = np.r_[np.arange(-M, 0), np.arange(1, M+1)]
                X = np.random.choice(vals, size=(N, K))
                out_A = TPM_A.compute_output(X)
                out_B = TPM_B.compute_output(X)
                
                if(out_A == out_B):
                    sum_matches +=1
                    TPM_A.update(X, out_B)
                    TPM_B.update(X, out_A)
                if(np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                    results[1] += sum_matches
                    results[2] += iterations
                    results[3] += math.log(2**iterations, 2*L)
                    break
                if(iter == max_iterations):
                    results[0]+=1

        if(results[0] != iter_sum):
            results[1] /= (iter_sum - results[0])
            results[2] /= (iter_sum - results[0])
            results[3] /= (iter_sum - results[0]) #Уменьшение ключа (разглашенная информация)
        
        else:
            results[2] = 0
    results[0] /= iter_sum #FER
    resultsZ.append(results)
    print(iiii, resultsZ[iiii])
    iiii+=1

    df = pd.DataFrame(resultsZ)

    df.to_excel('resultsZwithoutAlgCheck.xlsx', index=False, header=False)

def sync_withTCounter_risingQBER(n, Bits, N, K, M, TLimit):
    L = 2**Bits
    L = L // 2
    resultsQ = []
    iter_sum = 1000
    iiii = 0
    for Q in np.arange(0.005, 0.121, 0.005):
        results = [0,0,0,0,0,0] #Отказы(FER), среднее количество раундов, среднее количество итераций, уменьшение ключа (разглашенная информация),количество верных синхронизаций, количество ложных синхронизаций
        for i in range(iter_sum):
            keySlice_A, keySlice_B = createKey(n,Q)
            weights_A = binary_to_decimal(keySlice_A, Bits)
            weights_B = binary_to_decimal(keySlice_B, Bits)
            arrayWeights_A = weights_A
            arrayWeights_B = weights_B
            arrayWeights_A = list_to_matrix(arrayWeights_A, N, K)
            arrayWeights_B = list_to_matrix(arrayWeights_B, N, K)
            TPM_A = TreeParityMachine(N, K, L, arrayWeights_A)
            TPM_B = TreeParityMachine(N, K, L, arrayWeights_B)
            iter = 0
            iterations = 0
            max_iterations = 1000
            Tcounter = 0
            sum_matches = 0
            while(iter < max_iterations):
                iter += 1
                iterations += 1
                vals = np.r_[np.arange(-M, 0), np.arange(1, M+1)]
                X = np.random.choice(vals, size=(N, K))
                out_A = TPM_A.compute_output(X)
                out_B = TPM_B.compute_output(X)
                if(out_A == out_B):
                    sum_matches += 1
                    Tcounter += 1
                    TPM_A.update(X, out_B)
                    TPM_B.update(X, out_A)
                else:
                    Tcounter = 0
                if (Tcounter == TLimit):
                    results[1] += sum_matches
                    results[2] += iterations
                    results[3] += math.log(2**iterations, 2*L)
                    if(np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                        results[4] +=1
                    else:
                        results[5] +=1
                    break

                if(iter == max_iterations):
                    results[0]+=1

    
        if(results[0] != iter_sum):
            results[1] /= (iter_sum - results[0])
            results[2] /= (iter_sum - results[0])
            results[4] /= (iter_sum - results[0])
            results[5] /= (iter_sum - results[0])
            results[3] /= (iter_sum - results[0]) #Уменьшение ключа (разглашенная информация)
        else:
            results[1] = 0
            results[2] = 0
            results[4] = 0
            results[5] = 0
            results[3] = 0
        
        results[0] /= iter_sum #FER
    
    
        resultsQ.append(results)
        print(iiii, resultsQ[iiii])
        iiii+=1

    df = pd.DataFrame(resultsQ)

    df.to_excel('resultsQWithTcounter.xlsx', index=False, header=False)

def sync_withTCounter_risingL(N, K, Q, TLimit):
    resultsZ = []
    iter_sum = 1000
    iiii=0
    for Bits in range(1, 10):
        n = Bits*K*N
        L = 2**Bits
        L = L // 2
        M = L
        results = [0,0,0,0,0,0] #Отказы(FER), среднее количество раундов, среднее количество итераций, уменьшение ключа (разглашенная информация),количество верных синхронизаций, количество ложных синхронизаций
        for i in range(iter_sum):
            keySlice_A, keySlice_B = createKey(n,Q)
            weights_A = binary_to_decimal(keySlice_A, Bits)
            weights_B = binary_to_decimal(keySlice_B, Bits)
            arrayWeights_A = weights_A
            arrayWeights_B = weights_B
            arrayWeights_A = list_to_matrix(arrayWeights_A, N, K)
            arrayWeights_B = list_to_matrix(arrayWeights_B, N, K)
            TPM_A = TreeParityMachine(N, K, L, arrayWeights_A)
            TPM_B = TreeParityMachine(N, K, L, arrayWeights_B)
            iter = 0
            iterations = 0
            max_iterations = 1000
            Tcounter = 0
            sum_matches = 0
            while(iter < max_iterations):
                iter += 1
                iterations +=1
                vals = np.r_[np.arange(-M, 0), np.arange(1, M+1)]
                X = np.random.choice(vals, size=(N, K))
                out_A = TPM_A.compute_output(X)
                out_B = TPM_B.compute_output(X)
                
                if(out_A == out_B):
                    sum_matches += 1
                    Tcounter += 1
                    TPM_A.update(X, out_B)
                    TPM_B.update(X, out_A)
                else:
                    Tcounter = 0
                if (Tcounter == TLimit):
                    results[1] += sum_matches
                    results[2] += iterations
                    results[3] += math.log(2**iterations, 2*L)
                    if(np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                        results[4] +=1
                    else:
                        results[5] +=1
                    break

                if(iter == max_iterations):
                    results[0]+=1

  
        if(results[0] != iter_sum):
            results[1] /= (iter_sum - results[0])
            results[2] /= (iter_sum - results[0])
            results[4] /= (iter_sum - results[0])
            results[5] /= (iter_sum - results[0])
            results[3] /= (iter_sum - results[0]) #Уменьшение ключа (разглашенная информация)
        else:
            results[1] = 0
            results[2] = 0
            results[4] = 0
            results[5] = 0
            results[3] = 0
        
        results[0] /= iter_sum #FER
        
        
        resultsZ.append(results)
        print(iiii, resultsZ[iiii])
        iiii+=1

    df = pd.DataFrame(resultsZ)

    df.to_excel('resultsZWithTcounter.xlsx', index=False, header=False)

def sync_withPolynom_risingQBER(n, Bits, N, K, M):
    L = 2**Bits
    L = L // 2
    resultsQ = []
    iter_sum = 1000
    iiii = 0
    for Q in np.arange(0.005, 0.121, 0.005):
        results = [0,0,0,0,0,0] #Отказы(FER), среднее количество раундов, среднее количество итераций, уменьшение ключа (разглашенная информация),количество верных синхронизаций, количество ложных синхронизаций
        for i in range(iter_sum):
            k_i = list(range(1, N+1))
            k_j = list(range(1, K+1))
            keySlice_A, keySlice_B = createKey(n,Q)
            weights_A = binary_to_decimal(keySlice_A, Bits)
            weights_B = binary_to_decimal(keySlice_B, Bits)
            arrayWeights_A = weights_A
            arrayWeights_B = weights_B
            arrayWeights_A = list_to_matrix(arrayWeights_A, N, K)
            arrayWeights_B = list_to_matrix(arrayWeights_B, N, K)
            TPM_A = TreeParityMachine(N, K, L, arrayWeights_A)
            TPM_B = TreeParityMachine(N, K, L, arrayWeights_B)
            iter = 0
            iterations = 0
            max_iterations = 1000
            sum_matches = 0
            while(iter < max_iterations):
                iter += 1
                iterations += 1
                vals = np.r_[np.arange(-M, 0), np.arange(1, M+1)]
                X = np.random.choice(vals, size=(N, K))
                out_A = TPM_A.compute_output(X)
                out_B = TPM_B.compute_output(X)
                P_A = 0
                P_B = 1
                if(out_A == out_B):
                    sum_matches += 1
                    TPM_A.update(X, out_B)
                    TPM_B.update(X, out_A)
                    P_A = compute_polynomial_P(TPM_A.weights, k_i=k_i, k_j=k_j)
                    P_B = compute_polynomial_P(TPM_B.weights, k_i=k_i, k_j=k_j)

                    if (P_A == P_B) and (np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                        results[1] += sum_matches
                        results[2] += iterations
                        results[3] += math.log(2**iterations, 2*L)
                        results[4] += 1
                        break
                    
                    elif (P_A != P_B) and (np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                        results[1] += sum_matches
                        results[2] += iterations
                        results[3] += math.log(2**iterations, 2*L)
                        results[5] += 1
                        break
                    
                    elif (P_A == P_B) and (not np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                        results[1] += sum_matches
                        results[2] += iterations
                        results[3] += math.log(2**iterations, 2*L)
                        results[5] += 1
                        break

                if(iter == max_iterations):
                    results[0]+=1


        
        if(results[0] != iter_sum):
            results[1] /= (iter_sum - results[0])
            results[2] /= (iter_sum - results[0])
            results[4] /= (iter_sum - results[0])
            results[5] /= (iter_sum - results[0])
            results[3] /= (iter_sum - results[0]) #Уменьшение ключа (разглашенная информация)
        else:
            results[1] = 0
            results[2] = 0
            results[4] = 0
            results[5] = 0
            results[3] = 0
        
        results[0] /= iter_sum #FER
        
        
        resultsQ.append(results)
        print(iiii, resultsQ[iiii])
        iiii+=1

    df = pd.DataFrame(resultsQ)

    df.to_excel('resultsQ_polynom.xlsx', index=False, header=False)

def sync_withPolynom_risingL(N, K, Q):
    resultsZ = []
    iter_sum = 1000
    iiii=0
    for Bits in range(1, 10):
        n = Bits*K*N
        L = 2**Bits
        L = L // 2
        M = L
        results = [0,0,0,0,0,0]
        k_i = list(range(1, K+1))
        k_j = list(range(1, N+1))
        for i in range(iter_sum):
            keySlice_A, keySlice_B = createKey(n,Q)
            weights_A = binary_to_decimal(keySlice_A, Bits)
            weights_B = binary_to_decimal(keySlice_B, Bits)
            arrayWeights_A = weights_A
            arrayWeights_B = weights_B
            arrayWeights_A = list_to_matrix(arrayWeights_A, K, N)
            arrayWeights_B = list_to_matrix(arrayWeights_B, K, N)
            TPM_A = TreeParityMachine(K, N, L, arrayWeights_A)
            TPM_B = TreeParityMachine(K, N, L, arrayWeights_B)
            iter = 0
            iterations = 0
            max_iterations = 1000
            sum_matches = 0
            while(iter < max_iterations):
                iter += 1
                iterations += 1
                vals = np.r_[np.arange(-M, 0), np.arange(1, M+1)]
                X = np.random.choice(vals, size=(K, N))
                out_A = TPM_A.compute_output(X)
                out_B = TPM_B.compute_output(X)
                P_A = 0
                P_B = 1
                if(out_A == out_B):
                    sum_matches += 1
                    TPM_A.update(X, out_B)
                    TPM_B.update(X, out_A)

                    P_A = compute_polynomial_P(TPM_A.weights, k_i=k_i, k_j=k_j)
                    P_B = compute_polynomial_P(TPM_B.weights, k_i=k_i, k_j=k_j)
                    if (P_A == P_B) and (np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                        results[1] += sum_matches
                        results[2] += iterations
                        results[3] += math.log(2**iterations, 2*L)
                        results[4] += 1
                        break
                
                    elif (P_A != P_B) and (np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                        results[1] += sum_matches
                        results[2] += iterations
                        results[3] += math.log(2**iterations, 2*L)
                        results[5] += 1
                        break
                
                    elif (P_A == P_B) and (not np.array_equal(TPM_A.weights.flatten(), TPM_B.weights.flatten())):
                        results[1] += sum_matches
                        results[2] += iterations
                        results[3] += math.log(2**iterations, 2*L)
                        results[5] += 1
                        break
                
                if(iter == max_iterations):
                    results[0]+=1
        
        if(results[0] != iter_sum):
            results[1] /= (iter_sum - results[0])
            results[2] /= (iter_sum - results[0])
            results[4] /= (iter_sum - results[0])
            results[5] /= (iter_sum - results[0])
            results[3] /= (iter_sum - results[0]) #Уменьшение ключа (разглашенная информация)
        else:
            results[1] = 0
            results[2] = 0
            results[4] = 0
            results[5] = 0
            results[3] = 0
        
        results[0] /= iter_sum #FER

        resultsZ.append(results)
        print(iiii, resultsZ[iiii])
        iiii+=1

    df = pd.DataFrame(resultsZ)

    df.to_excel('resultsZ_polynomial_exactQBER005.xlsx', index=False, header=False)


n = 512 # Длина последовательности
Bits = 4 # Количество бит в блоке при переводе в веса
N = 8 # Количество нейронов в скрытом слое
K = 16 # Количество входов в нейроны скрытого слоя
M = 2**Bits // 2 # Ширина диапазона входного вектора X
Q = 0.05 # QBER
TLimit = 50 # Условие останова счетчика
AlgCheck = "Without" #Выбор алгоритма согласования


if AlgCheck == 'Without':
    sync_withoutAlgCheck_risingQBER(n, Bits, N, K, M)
    sync_withoutAlgCheck_risingL(N,K,Q)
elif AlgCheck == 'Counter':
    sync_withTCounter_risingQBER(n, Bits, N, K, M, TLimit)
    sync_withTCounter_risingL(N, K, Q, TLimit)
elif AlgCheck == 'Polynom':
    sync_withPolynom_risingQBER(n,Bits, N, K, M)
    sync_withPolynom_risingL(N, K, Q)

