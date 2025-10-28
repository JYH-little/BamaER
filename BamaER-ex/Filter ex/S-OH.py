# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
import pandas as pd
import random
import math
import numpy
import numpy as np
from numpy.linalg import norm
from joblib import Parallel, delayed
import copy

# 获取数据集中学生的id,questions,concepts,concept_preds,merged_data(知识点的覆盖率)
def R_q(path):
    data = pd.read_csv(path, sep=',')
    
    grouped = data.groupby('orirow').agg({
        'questions': list,
        'concepts': list,
        'concept_preds': list,
        'merged_data': list
    }).reset_index()
    
    df = pd.DataFrame(grouped)

    def process_row(row):
        unique_concepts = []
        unique_min_preds = []
        unique_merged = []
        seen_concepts = set()
        concept_data = zip(row['concepts'], row['concept_preds'], row['merged_data'])
        
        for concept, pred, merged in concept_data:
            if concept not in seen_concepts:
                seen_concepts.add(concept)
                unique_concepts.append(concept)
                unique_min_preds.append(pred)
                unique_merged.append(merged)
            else:
                index = unique_concepts.index(concept)
                if pred < unique_min_preds[index]:
                  unique_min_preds[index] = pred
                  unique_merged[index] = merged
        
        return pd.Series({
            'orirow': row['orirow'],
            'questions': row['questions'],
            'unique_concepts': unique_concepts,
            'unique_preds': unique_min_preds,
            'pkc': unique_merged
        })

    processed_df = df.apply(process_row, axis=1)

    return processed_df
# 获取每个问题所包含的知识点
def Que_cp(path):
    df = pd.read_csv(path, delimiter='\t')

  
    df_sorted = df.sort_values(by='questions')

   
    grouped = df_sorted.groupby('questions').agg({
        'concepts': lambda x: list(set(x))
    }).reset_index()

    return grouped
# 获取每个学生对应知识点的iwkc
def iwkc(path):
    data = pd.read_csv(path, sep=',')
    grouped = data.groupby('orirow').agg({
        'concepts': list,
        'late_trues': list
    }).reset_index()
    results = []
    for index, row in grouped.iterrows():
        orirow = row['orirow']
        concepts = row['concepts']
        late_trues = row['late_trues']
        concept_dict = {}
        for concept, late_true in zip(concepts, late_trues):
            if concept not in concept_dict:
                concept_dict[concept] = {'count': 0, 'late_trues_1_count': 0}
            concept_dict[concept]['count'] += 1
            if late_true == 1:
                concept_dict[concept]['late_trues_1_count'] += 1
        concept_list = list(concept_dict.keys())
        count_list = [v['count'] for v in concept_dict.values()]
        late_trues_1_count_list = [v['late_trues_1_count'] for v in concept_dict.values()]
        iwkc_list = [1-(late_trues_1_count / count )for late_trues_1_count, count in zip(late_trues_1_count_list, count_list)]
        
        orirow_results = {
            'orirow': orirow,
            'concept': concept_list,
            'kat': count_list,
            'krt': late_trues_1_count_list,
            'iwkc': iwkc_list
        }
        
        results.append(orirow_results)
    result_df = pd.DataFrame(results)
    return result_df

path = 'C:\\Users\\13612\Desktop\\MulOER-SAN\\select\\over2.txt'

r_q = R_q(path)
que_cp = Que_cp('C:\\Users\\13612\\Desktop\\MulOER-SAN\\select\\new_data1.txt')
iw_kc = iwkc(path)


print("The student's status:")
print(r_q)
print('The concept of knowledge contained in each question:')
print(que_cp)
print('The student correct rate of each knowledge point')
print(iw_kc)

orirow_data = r_q['orirow']
u_concepts = r_q['unique_concepts']
u_preds = r_q['unique_preds']
u_pkc = r_q['pkc']
q_concepts = que_cp['concepts']
i_concepts = iw_kc['concept']
iw_kc = iw_kc['iwkc']
#print(q_concepts[2153])
#print(q_concepts[124])
q_kc = []
u_kc = []
i_kc = []
kc = []
all_kc = []
all_scores = []
all_dis = []
all_diss = []

# 对每个问题所对应的知识点进行编码，若包含这个知识点则该知识点位置为1，否则为0(q_kc[0] = [1,0,0,0,0,0......])
for kc in q_concepts:
  concepts_list = [0] * 123
  for concept in kc:
    concepts_list[concept] = 1
  q_kc.append(concepts_list)
# 对学生所掌握的知识点进行编码，对应位置为学生对该知识点的掌握程度
for index,concepts in enumerate(u_concepts):
   concepts_list = [0] * 123
   j = 0
   for i in concepts:
     concepts_list[i] = u_pkc[index][j]
     j+=1
   u_kc.append(concepts_list)
# 进行知识覆盖率的计算，先对i_concepts进行编码，再对iwkc进行编码，最后两个相乘得到知识覆盖率pkc
for index,concepts in enumerate(i_concepts):
   concepts_list = [1] * 123
   j = 0
   for i in concepts:
     concepts_list[i] = iw_kc[index][j]
     j+=1
   i_kc.append(concepts_list)
if not isinstance(u_kc, np.ndarray):
    u_kc = np.array(u_kc)

if not isinstance(i_kc, np.ndarray):
    i_kc = np.array(i_kc)

pkc = u_kc * i_kc

# 求取学生的知识与每个问题知识点的余弦相似度
def calculate_cosine_similarity_matrix(pkc, q_kc):
    u_kc_matrix = np.array(pkc)
    q_kc_matrix = np.array(q_kc)
    dot_product_matrix = np.dot(u_kc_matrix, q_kc_matrix.T)
    u_norms = np.linalg.norm(u_kc_matrix, axis=1, keepdims=True)
    q_norms = np.linalg.norm(q_kc_matrix, axis=1, keepdims=True)
    u_norms[u_norms == 0] = 1
    q_norms[q_norms == 0] = 1
    similarity_matrix = dot_product_matrix / (u_norms @ q_norms.T)

    similarity_matrix = np.nan_to_num(similarity_matrix)
    
    return similarity_matrix
sim_kc = calculate_cosine_similarity_matrix(pkc,q_kc)
sim_kc_2 = np.square(sim_kc)
# 求取学生对于每个问题的难度 Dr,和与预设难度的距离 Dis(0.7 - dr)
for use_id in range(len(orirow_data)):
    for q in q_concepts:
        q_r = 1
        for i in q:
            if i in u_concepts[use_id]:
                q_r *= u_preds[use_id][u_concepts[use_id].index(i)]
            else:
                q_r *= 0
                dr = 1
                dis = (0.7 - dr)**2
                d = abs(0.7-dr)
                break
            dr = 1 - q_r
            dis = (0.7 - dr)**2
            d = abs(0.7-dr)
        all_scores.append(dr)
        all_dis.append(dis)
        all_diss.append(d)

def split_list(data, group_size=13392):
    grouped_data = [data[i:i + group_size] for i in range(0, len(data), group_size)]
    return grouped_data

D_q = split_list(all_scores)
dis = split_list(all_dis)
diss = split_list(all_diss)
# print(type(dis))
# dis = np.array(dis)
ac_1 = np.sqrt(dis)
# 计算 Ω
sum = sim_kc_2 + dis
ou = sum

# 根据Ω从小到大来选前200个习题，这就是候选集cs
def get_top_200_min_indices(data):
    indexed_data = list(enumerate(data))
    top = sorted(indexed_data, key=lambda x: x[1])
    top_200 = []
    n = 0
    m = 0
    a = 0 
    for i in top:
        if n < 120:
            top_200.append(i)
            a = q_concepts[i[0]]
            n+=1
            m += 1
            if m == 200:
                break
        if n >= 120 and a != q_concepts[i[0]]:
            top_200.append(i)
            n = 0
            m += 1
            if m == 200:
                break
    top_200_values = [x[1] for x in top_200]
    top_200_indices = [x[0] for x in top_200]
    
    return top_200_values, top_200_indices

ex = []
ac = []
for a in ou:
    top_200_values, top_200_indices = get_top_200_min_indices(a)
    ex.append(top_200_indices)

students = []
exercises = []
for i,exercise in enumerate(ex):
    students.append(i)
    exercises.append(exercise)
df_ex = pd.DataFrame({
    'students': students,
    'exercise': exercises
})
print('CS_EXERCISE:')
print(df_ex)

# 进行麻雀群算法，获取对应的习题集合
# 适应度函数的计算
def CaculateFitness(X,fun,q_kc,array):
    pop = X.shape[0]
    fitness = np.zeros([pop, 1])
    #print('fitness_2:',fitness)
    for i in range(pop):
        fitness[i] = torch.tensor(fun(X[i, :],q_kc,array))
    #print('fitness_3:',fitness)
    return fitness

# 适应度函数
def fitness_set(xx,q_kc,array):
    d = 0
    for i in range(len(xx)):
      for j in range(i+1,len(xx)):
          index_i = int(xx[i] - 1)
          index_j = int(xx[j] - 1)
          distance = math.sqrt(np.sum([(m - n)**2 for m, n in zip(q_kc[array[index_i]], q_kc[array[index_j]])]))
          d += distance
    return d

# 适应度排序
def SortFitness(Fit):
    fitness = np.sort(Fit, axis=0)[::-1]
    index = np.argsort(Fit, axis=0)[::-1]
    return fitness,index
def SortPosition(X,index):
    Xnew = np.zeros(X.shape)
    for i in range(X.shape[0]):
        Xnew[i,:] = X[index[i],:]
    return Xnew

# 更新生产者的位置
def PDUpdate(X, PDNumber, ST, Max_iter, dim):
    X_new = copy.copy(X)
    R2 = random.random()
    for p in range(PDNumber):
            if R2 < ST:
                X_new[p, :] = X[p, :] * np.exp(-p / (random.random() * Max_iter))
            else:
               X_new[p, :] = X[p, :] + np.random.randn(20) 
    return X_new
# 更新拾荒者的位置
def JDUpdate(X, JDNumber, pop, dim, PDNumber):
    X_new = copy.copy(X)
    for i in range(JDNumber):
        a = PDNumber + i 
        if i > (JDNumber) / 2:
                X_new[a, :] = np.random.randn(1,20) * np.exp((X[-1, :] - X[a, :]) / i ** 2)
        else:
                A = np.random.choice([1, -1], size=(1, dim))
                A_T = np.transpose(A)
                A =  np.dot(A_T,(np.dot(A, A_T))^(-1))
                AA = np.dot(np.abs(X[a, :] - X[PDNumber-1, :]),A)*np.ones([1,dim])
                #print(f"AA shape: {AA.shape}")
                X_new[a, :] = X[PDNumber-1, :] + AA
    return X_new
#更新警惕者的位置
def SDUpdate(X, pop, SDNumber, fitness, BestF):
    X_new = copy.copy(X)
    dim = X.shape[1]
    Temp = range(pop)
    RandIndex = random.sample(Temp, pop)
    SDchooseIndex = RandIndex[0:SDNumber]
    for i in range(SDNumber):
            if fitness[SDchooseIndex[i]] > BestF:
                X_new[SDchooseIndex[i], :] = X[0, j] + np.random.randn(1,20) * np.abs(X[SDchooseIndex[i], :] - X[0, :])
            elif fitness[SDchooseIndex[i]] == BestF:
                K = 2 * random.random() - 1
                X_new[SDchooseIndex[i], :] = X[SDchooseIndex[i], :] + K * (
                        np.abs(X[SDchooseIndex[i], :] - X[-1, :]) / (fitness[SDchooseIndex[i]] - fitness[-1] + 10E-8))
    return X_new
# 检测边缘
def BorderCheck(X,ub,lb,pop,dim):
    for i in range(pop):
        for j in range(dim):
            if X[i,j]>ub[j]:
              while True:
                a = np.random.rand() * (ub[j] - lb[j]) + lb[j]
                if int(a) not in X[i,:].astype(int):
                    X[i, j] = a
                    break
            elif X[i,j]<lb[j]:
                while True:
                  a = np.random.rand() * (ub[j] - lb[j]) + lb[j]
                  if int(a) not in X[i,:].astype(int):
                      X[i, j] = a
                      break
    return X

def HO(SearchAgents, Max_iterations, upperbound, lowerbound, dimension, fitness):

    # 初始化上下界
    lowerbound = torch.ones(dimension) * lowerbound
    upperbound = torch.ones(dimension) * upperbound

    # 初始化种群
    X = lowerbound + torch.rand(SearchAgents, dimension) * (upperbound - lowerbound)

    # 计算初始种群的适应度
    fit = torch.tensor([fitness(X[i, :]) for i in range(SearchAgents)])

    # 记录最优解
    best, location = torch.min(fit, 0)
    Xbest = X[location, :].clone()
    fbest = best.clone()
    best_so_far = torch.zeros(Max_iterations)

    # 主循环
    for t in range(Max_iterations):
        if t > 0:
            best, location = torch.min(fit, 0)
            if best < fbest:
                fbest = best.clone()
                Xbest = X[location, :].clone()

        # 阶段1：河马在河流或池塘中的位置更新（探索）
        for i in range(SearchAgents // 2):
            Dominant_hippopotamus = Xbest.clone()
            I1 = torch.randint(1, 3, (1,)).item()
            I2 = torch.randint(1, 3, (1,)).item()
            Ip1 = torch.randint(0, 2, (2,)).float()
            RandGroupNumber = torch.randint(1, SearchAgents + 1, (1,)).item()
            RandGroup = torch.randperm(SearchAgents)[:RandGroupNumber]

            # 随机群体的均值
            MeanGroup = X[RandGroup, :].mean(dim=0) if len(RandGroup) > 1 else X[RandGroup[0], :].clone()

            Alfa = [
                (I2 * torch.rand(dimension) + (1 - Ip1[0])),
                2 * torch.rand(dimension) - 1,
                torch.rand(dimension),
                (I1 * torch.rand(dimension) + (1 - Ip1[1])),
                torch.rand(1).item()
            ]

            A = Alfa[torch.randint(0, 5, (1,)).item()]
            B = Alfa[torch.randint(0, 5, (1,)).item()]
            X_P1 = X[i, :] + torch.rand(1) * (Dominant_hippopotamus - I1 * X[i, :])
            T = torch.exp(-t / Max_iterations)

            if T > 0.6:
                X_P2 = X[i, :] + A * (Dominant_hippopotamus - I2 * MeanGroup)
            else:
                if torch.rand(1).item() > 0.5:
                    X_P2 = X[i, :] + B * (MeanGroup - Dominant_hippopotamus)
                else:
                    X_P2 = lowerbound + torch.rand(dimension) * (upperbound - lowerbound)

            X_P2 = torch.clamp(X_P2, lowerbound, upperbound)

            F_P1 = fitness(X_P1)
            if F_P1 < fit[i]:
                X[i, :] = X_P1.clone()
                fit[i] = F_P1

            F_P2 = fitness(X_P2)
            if F_P2 < fit[i]:
                X[i, :] = X_P2.clone()
                fit[i] = F_P2

        # 阶段2：河马防御捕食者（探索）
        for i in range(SearchAgents // 2, SearchAgents):
            predator = lowerbound + torch.rand(dimension) * (upperbound - lowerbound)
            F_HL = fitness(predator)
            distance2Leader = torch.abs(predator - X[i, :])
            b = torch.FloatTensor(1).uniform_(2, 4).item()
            c = torch.FloatTensor(1).uniform_(1, 1.5).item()
            d = torch.FloatTensor(1).uniform_(2, 3).item()
            l = torch.FloatTensor(1).uniform_(-2 * np.pi, 2 * np.pi).item()
            RL = 0.05 * torch.tensor(np.random.standard_cauchy(size=(SearchAgents, dimension))).float()

            if fit[i] > F_HL:
                X_P3 = RL[i, :] * predator + (b / (c - d * torch.cos(l))) * (1 / distance2Leader)
            else:
                X_P3 = RL[i, :] * predator + (b / (c - d * torch.cos(l))) * (1 / (2 * distance2Leader + torch.rand(dimension)))

            X_P3 = torch.clamp(X_P3, lowerbound, upperbound)

            F_P3 = fitness(X_P3)
            if F_P3 < fit[i]:
                X[i, :] = X_P3.clone()
                fit[i] = F_P3

        # 阶段3：河马逃避捕食者（开发）
        for i in range(SearchAgents):
            LO_LOCAL = lowerbound / t
            HI_LOCAL = upperbound / t
            Alfa = [
                2 * torch.rand(dimension) - 1,
                torch.rand(1).item(),
                torch.randn(dimension)
            ]
            D = Alfa[torch.randint(0, 3, (1,)).item()]
            X_P4 = X[i, :] + torch.rand(1) * (LO_LOCAL + D * (HI_LOCAL - LO_LOCAL))
            X_P4 = torch.clamp(X_P4, lowerbound, upperbound)

            F_P4 = fitness(X_P4)
            if F_P4 < fit[i]:
                X[i, :] = X_P4.clone()
                fit[i] = F_P4

        best_so_far[t] = fbest
        Best_score = fbest
        Best_pos = Xbest
        HO_curve = best_so_far

    return Best_pos, Best_score, HO_curve

for array in ex[0:10]:
    SearchAgents = 50
    Max_iterations = 200
    upperbound = 200 
    lowerbound = 1 
    dimension = 20 
    lowerbound = torch.ones(dimension) * lowerbound
    upperbound = torch.ones(dimension) * upperbound

    # 初始化种群
    X = np.zeros([SearchAgents, dimension], dtype=int)
    for i in range(SearchAgents):
      b = []
      for j in range(dimension):
        while True:
          a =  np.random.randint(1, 201)
          if a not in b:
            X[i,j] = a
            b.append(a)
            break
    # 计算初始种群的适应度
    fit = torch.tensor(CaculateFitness(X, fitness_set, q_kc, array))

    # 记录最优解
    best, location = torch.min(fit, 0)
    Xbest = torch.tensor(X[location, :]).clone()
    fbest = best.clone()
    best_so_far = torch.zeros(Max_iterations)

    # 主循环
    for t in range(Max_iterations):
        if t > 0:
            best, location = torch.min(fit, 0)
            if best < fbest:
                fbest = best.clone()
                Xbest = X[location, :].clone()

        # 阶段1：河马在河流或池塘中的位置更新（探索）
        for i in range(SearchAgents // 2):
            Dominant_hippopotamus = Xbest.clone()
            I1 = torch.randint(1, 3, (1,)).item()
            I2 = torch.randint(1, 3, (1,)).item()
            Ip1 = torch.randint(0, 2, (2,)).float()
            RandGroupNumber = torch.randint(1, SearchAgents + 1, (1,)).item()
            RandGroup = torch.randperm(SearchAgents)[:RandGroupNumber]

            # 随机群体的均值
            MeanGroup = torch.tensor(X[RandGroup, :].mean(dim=0) if len(RandGroup) > 1 else X[RandGroup[0], :]).clone()

            Alfa = [
                (I2 * torch.rand(dimension) + (1 - Ip1[0])),
                2 * torch.rand(dimension) - 1,
                torch.rand(dimension),
                (I1 * torch.rand(dimension) + (1 - Ip1[1])),
                torch.rand(1).item()
            ]

            A = Alfa[torch.randint(0, 5, (1,)).item()]
            B = Alfa[torch.randint(0, 5, (1,)).item()]
            X_P1 = X[i, :] + torch.rand(1) * (Dominant_hippopotamus - I1 * X[i, :])
            T = torch.exp(-t / Max_iterations)

            if T > 0.6:
                X_P2 = X[i, :] + A * (Dominant_hippopotamus - I2 * MeanGroup)
            else:
                if torch.rand(1).item() > 0.5:
                    X_P2 = X[i, :] + B * (MeanGroup - Dominant_hippopotamus)
                else:
                    X_P2 = lowerbound + torch.rand(dimension) * (upperbound - lowerbound)

            X_P2 = torch.clamp(X_P2, lowerbound, upperbound)

            F_P1 = fitness_set(X_P1,q_kc,array)
            if F_P1 < fit[i]:
                X[i, :] = X_P1.clone()
                fit[i] = F_P1

            F_P2 = fitness_set(X_P2,q_kc,array)
            if F_P2 < fit[i]:
                X[i, :] = X_P2.clone()
                fit[i] = F_P2

        # 阶段2：河马防御捕食者（探索）
        for i in range(SearchAgents // 2, SearchAgents):
            predator = lowerbound + torch.rand(dimension) * (upperbound - lowerbound)
            F_HL = CaculateFitness(predator,fitness_set,q_kc,array)
            distance2Leader = torch.abs(predator - X[i, :])
            b = torch.FloatTensor(1).uniform_(2, 4).item()
            c = torch.FloatTensor(1).uniform_(1, 1.5).item()
            d = torch.FloatTensor(1).uniform_(2, 3).item()
            l = torch.FloatTensor(1).uniform_(-2 * np.pi, 2 * np.pi).item()
            RL = 0.05 * torch.tensor(np.random.standard_cauchy(size=(SearchAgents, dimension))).float()

            if fit[i] > F_HL:
                X_P3 = RL[i, :] * predator + (b / (c - d * torch.cos(l))) * (1 / distance2Leader)
            else:
                X_P3 = RL[i, :] * predator + (b / (c - d * torch.cos(l))) * (1 / (2 * distance2Leader + torch.rand(dimension)))

            X_P3 = torch.clamp(X_P3, lowerbound, upperbound)

            F_P3 = CaculateFitness(X_P3,fitness_set,q_kc,array)
            if F_P3 < fit[i]:
                X[i, :] = X_P3.clone()
                fit[i] = F_P3

        # 阶段3：河马逃避捕食者（开发）
        for i in range(SearchAgents):
            LO_LOCAL = lowerbound / t
            HI_LOCAL = upperbound / t
            Alfa = [
                2 * torch.rand(dimension) - 1,
                torch.rand(1).item(),
                torch.randn(dimension)
            ]
            D = Alfa[torch.randint(0, 3, (1,)).item()]
            X_P4 = X[i, :] + torch.rand(1) * (LO_LOCAL + D * (HI_LOCAL - LO_LOCAL))
            X_P4 = torch.clamp(X_P4, lowerbound, upperbound)

            F_P4 = CaculateFitness(X_P4,fitness_set,q_kc,array)
            if F_P4 < fit[i]:
                X[i, :] = X_P4.clone()
                fit[i] = F_P4

        best_so_far[t] = fbest
        Best_score = fbest
        Best_pos = Xbest
        HO_curve = best_so_far
        print('Best_pos:',Best_pos)
  