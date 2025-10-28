import sys
import os
import os.path
import glob
import logging
import argparse
import numpy as np
import torch
from load_data import DATA
from run import train, test
from utils import try_makedirs, load_model, get_file_name_identifier

def train_one_dataset(params, file_name, train_data, valid_data):
    
    model = load_model(params)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params.lr, betas=(0.9, 0.999), eps=1e-8)
    print("\n")

    all_train_loss = {}
    all_train_acc = {}
    all_train_auc = {}
    all_valid_loss = {}
    all_valid_acc = {}
    all_valid_auc = {}
    best_valid_auc = 0

    for idx in range(params.max_iter):
        # Train Model
        train_loss, train_acc, train_auc = train(
            model, params, optimizer, train_data, label='Train')
        # Validation step
        valid_loss, valid_acc, valid_auc = test(
            model,  params, optimizer, valid_data, label='Valid')

        print('epoch', idx + 1)
        print("valid_auc\t", valid_auc, "\ttrain_auc\t", train_auc)
        print("valid_acc\t", valid_acc, "\ttrain_acc\t", train_acc)
        print("valid_loss\t", valid_loss, "\ttrain_loss\t", train_loss)

        try_makedirs('model')
        try_makedirs(os.path.join('model', params.model))
        try_makedirs(os.path.join('model', params.model, params.save))

        all_valid_auc[idx + 1] = valid_auc
        all_train_auc[idx + 1] = train_auc
        all_valid_loss[idx + 1] = valid_loss
        all_train_loss[idx + 1] = train_loss
        all_valid_acc[idx + 1] = valid_acc
        all_train_acc[idx + 1] = train_acc
        if valid_auc > best_valid_auc:
            path = os.path.join('model', params.model,
                                params.save,  file_name) + '_*'
            for i in glob.glob(path):
                os.remove(i)
            best_valid_auc = valid_auc
            best_epoch = idx+1
            torch.save({'epoch': idx,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': train_loss,
                        },
                       os.path.join('model', params.model, params.save,
                                    file_name)+'_' + str(idx+1)
                       )
    try_makedirs('result')
    try_makedirs(os.path.join('result', params.model))
    try_makedirs(os.path.join('result', params.model, params.save))
    f_save_log = open(os.path.join(
        'result', params.model, params.save, file_name), 'w')
    f_save_log.write("valid_auc:\n" + str(all_valid_auc) + "\n\n")
    f_save_log.write("train_auc:\n" + str(all_train_auc) + "\n\n")
    f_save_log.write("valid_loss:\n" + str(all_valid_loss) + "\n\n")
    f_save_log.write("train_loss:\n" + str(all_train_loss) + "\n\n")
    f_save_log.write("valid_acc:\n" + str(all_valid_acc) + "\n\n")
    f_save_log.write("train_acc:\n" + str(all_train_acc) + "\n\n")
    f_save_log.close()
    return best_epoch

def test_one_dataset(params, file_name, test_data, best_epoch):
    print("\n\nStart testing ......................\n Best epoch:", best_epoch)
    model = load_model(params)

    checkpoint = torch.load(os.path.join(
        'model', params.model, params.save, file_name) + '_'+str(best_epoch))
    model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_acc, test_auc, target_list, pred_list, zhangwo = test(model, params, None, test_data, label='Test')
    # print(zhangwo)
    for p in model.parameters():
        if p.size(0) == params.n_skill+2 and params.n_skill > 0:
            print(p)
    print("\ntest_auc\t", test_auc)
    print("test_acc\t", test_acc)
    print("test_loss\t", test_loss)

    # Now Delete all the models
    path = os.path.join('model', params.model, params.save,  file_name) + '_*'
    for i in glob.glob(path):
        os.remove(i)
    return test_auc, test_acc, test_loss, target_list, pred_list, zhangwo

def get_auc(fold_num):
    # Parse Arguments
    parser = argparse.ArgumentParser(description='Script to test KT')
    # Basic Parameters
    parser.add_argument('--max_iter', type=int, default=100,
                        help='number of iterations')
    parser.add_argument('--train_set', type=int, default=fold_num)
    parser.add_argument('--seed', type=int, default=224, help='default seed')
 
    parser.add_argument('--optim', type=str, default='adam',
                        help='Default Optimizer')
    parser.add_argument('--batch_size', type=int,
                        default=24, help='the batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='learning rate')
    parser.add_argument('--maxgradnorm', type=float,
                        default=-1, help='maximum gradient norm')
    parser.add_argument('--final_fc_dim', type=int, default=512,
                        help='hidden state dim for final fc layer')

    # AKT Specific Parameter
    parser.add_argument('--d_model', type=int, default=256,
                        help='Transformer d_model shape')
    parser.add_argument('--d_ff', type=int, default=1024,
                        help='Transformer d_ff shape')
    parser.add_argument('--dropout', type=float,
                        default=0.05, help='Dropout rate')
    parser.add_argument('--n_block', type=int, default=1,
                        help='number of blocks')
    parser.add_argument('--n_head', type=int, default=8,
                        help='number of heads in multihead attention')
    parser.add_argument('--kq_same', type=int, default=1)

    # AKT-R Specific Parameter
    parser.add_argument('--l2', type=float,default=1e-5, help='l2 penalty for difficulty')

    # Datasets and Model
    parser.add_argument('--model', type=str, default='makt')
    parser.add_argument('--dataset', type=str, default="bridge2006")

    params = parser.parse_args()
    dataset = params.dataset

    if dataset in {"assist2009"}:
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset
        params.n_skill = 123
        params.n_exercise = 17728
        params.memory_size = 10

    if dataset in {"assist2017"}:
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset
        params.n_skill = 102
        params.n_exercise = 3162
        params.memory_size = 20

    if dataset in {"bridge2006"}:
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset
        params.n_skill = 511
        params.n_exercise = 104355
        params.memory_size = 10

    if dataset in {"algebra2005"}:
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset
        params.n_skill = 111
        params.n_exercise = 122983
        params.memory_size = 10
    
    if dataset in {"assist2012"}:
        params.batch_size = 24
        params.seqlen = 200
        params.data_dir = 'data/'+dataset
        params.data_name = dataset
        params.n_skill = 265
        params.n_exercise = 53021
        params.memory_size = 10

    params.save = params.data_name
    params.load = params.data_name

    # Setup
    dat = DATA(n_skill=params.n_skill, seqlen=params.seqlen, separate_char=',')

    seedNum = params.seed
    np.random.seed(seedNum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.maktual_seed(seedNum)
    np.random.seed(seedNum)
    file_name_identifier = get_file_name_identifier(params)

    ###Train- Test
    d = vars(params)
    for key in d:
        print('\t', key, '\t', d[key])

    #model path
    file_name = ''
    for item_ in file_name_identifier:
        file_name = file_name+item_[0] + str(item_[1])

    #下面一共需要修改6处

    train_data_path = 'XXXXXX'
    valid_data_path = 'XXXXXX'

    train_data = dat.load_data(train_data_path)
    valid_data = dat.load_data(valid_data_path)
    # Train and get the best episode
    best_epoch = train_one_dataset(
        params, file_name, train_data, valid_data)
    test_data_path = 'XXXXX'
    test_data = dat.load_test_data(
        test_data_path)
    auc, acc, loss, target_list, pred_list, zhangwo  = test_one_dataset(params, file_name, test_data, best_epoch)
    # print(pred_list)
    return test_data[-1], auc, acc, loss, target_list, pred_list ,zhangwo

if __name__ == '__main__':
    weight_auc = 0
    weight_acc = 0
    weight_loss = 0
    total_e_num = 0
    all_target_list = []
    all_pred_list = []
    for fold_num in range(1):
        test_e_num, auc, acc, loss, target_list, pred_list, zhangwo  = get_auc(fold_num)
        total_e_num += test_e_num
        weight_auc += test_e_num * auc
        weight_acc += test_e_num * acc
        weight_loss += test_e_num * loss
        all_target_list.append(target_list)
        all_pred_list.append(pred_list)
        zhangwo = zhangwo.tolist()
        zhangwo_list = [zhangwo[i:i+200] for i in range(0, len(zhangwo), 200)]
    all_pred = np.concatenate(all_pred_list, axis=0)
    all_target = np.concatenate(all_target_list, axis=0)
    print('AUC:\t', weight_auc / total_e_num)
    print('ACC:\t', weight_acc / total_e_num)
    print('Loss:\t', weight_loss / total_e_num)
    # print(zhangwo)
    print(len(zhangwo_list))

    changdu = []
    with open('XXXXX', 'r') as file_data:
        third_lines = []  # 存储列表结构的容器
            
        for lineID, line in enumerate(file_data):
            cleaned_line = line.strip()
            if lineID % 4 == 2:  # 筛选每4行的第3行
                # 将字符串转换为数字列表（例如 "1,0,0,1" → [1,0,0,1]）
                line_as_list = list(map(int, cleaned_line.split(',')))
                changdu.append(len(line_as_list))
    over_zhangwo = []
    current_index = 0      # 当前处理的zhangwo_list元素索引
    current_offset = 0     # 当前元素内已使用的长度
    for l in changdu:
        remaining_length = l
        
        while remaining_length > 0:
            # 获取当前可用的元素及其剩余可用长度
            current_element = zhangwo_list[current_index]
            available = len(current_element) - current_offset
            
            # 计算本次能取出的长度
            chunk_length = min(remaining_length, 200, available)
            chunk = current_element[current_offset : current_offset + chunk_length]
            over_zhangwo.append(chunk)
            
            # 更新剩余长度和偏移量
            remaining_length -= chunk_length
            current_offset += chunk_length
            
            # 如果当前元素已用完，切换到下一个元素
            if current_offset >= len(current_element):
                current_index += 1
                current_offset = 0
    over_zhangwo = [element for sublist in over_zhangwo for element in sublist]
    print(len(over_zhangwo))
    with open('XXXXXXX', "r", encoding="utf-8") as f:
        lines = f.readlines()

    # 检查原始数据是否已有标题行
    original_has_header = lines[0].strip().startswith("user_id")

    # 确定数据行范围（跳过原始标题行）
    data_lines = lines[1:] if original_has_header else lines

    # 生成新标题行（保留原始标题并添加新列）
    new_header = lines[0].strip() + ",zhangwo\n" if original_has_header else "user_id,problem_id,skill_id,correct,zhangwo\n"

    # 构建新内容
    new_lines = [new_header]
    for line, zhangwo_val in zip(data_lines, over_zhangwo):
        parts = line.strip().split(",")
        if len(parts) != 4:
            raise ValueError(f"行格式错误: {line}")
        new_line = f"{','.join(parts)},{zhangwo_val}\n"
        new_lines.append(new_line)

    # 写入文件
    with open('XXXXXXX', "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    
    
            