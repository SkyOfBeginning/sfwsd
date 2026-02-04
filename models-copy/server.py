import copy
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.buffer_dataset import MyTensorDataset
from models.client import Client


class Server_DF(object):

    def __init__(self,id,origin_model,client_num,task_num,subset,class_mask,lr,global_epoch,local_epoch,batch_size,device,method,args):
        self.id = id
        self.origin_model = origin_model

        # 保存后的prompt
        self.global_prompt = None

        self.client_num=client_num
        self.task_num = task_num
        self.clients =[]

        # 每个客户端对应一个set
        self.client_data = subset
        self.class_mask = class_mask

        # 客户端有的验证数据集

        self.lr = lr
        self.batch_size = batch_size
        self.global_epoch = global_epoch
        self.local_epoch = local_epoch
        self.device = device
        self.method = method


        self.args = args

        self.task_id = -1

    def init_client(self):
        print('Initialize clients')
        for i in range(self.client_num):
            # id, vit, task_per_global_epoch, subset, local_epoch, batch_size, lr, device, class_mask, args
            self.clients.append(Client(i, self.origin_model, self.global_epoch, self.client_data[i], self.local_epoch, self.batch_size, self.lr, self.device,self.class_mask[i],' ', self.args))

        print("Initialization completes")


    # avg LORA生成器
    def fed_avg(self, chosen_clients):
        local_As = [self.clients[i].local_model.A_generators.state_dict() for i in chosen_clients]
        local_Bs = [self.clients[i].local_model.B_generators.state_dict() for i in chosen_clients]

        # 2. 拷贝第一个作为初始结果
        result_As = deepcopy(local_As[0])
        result_Bs = deepcopy(local_Bs[0])

        # 3. 聚合 A_generators 参数
        for key in result_As.keys():
            for i in range(1, len(local_As)):  # 从第2个客户端开始累加
                result_As[key] += local_As[i][key]
            result_As[key] /= len(local_As)

        # 4. 聚合 B_generators 参数
        for key in result_Bs.keys():
            for i in range(1, len(local_Bs)):
                result_Bs[key] += local_Bs[i][key]
            result_Bs[key] /= len(local_Bs)


        self.global_A = deepcopy(self.clients[0].local_model.A_generators)
        self.global_A.load_state_dict(result_As)

        self.global_B = deepcopy(self.clients[0].local_model.B_generators)
        self.global_B.load_state_dict(result_Bs)

        return self.global_A,self.global_B


    # 本地端一个VAE，上传VAE生成伪特征然后对A B进行蒸馏
    def vae_distillation(self):
        local_vaes = []
        for i in range(self.client_num):
            local_vaes.append(self.clients[i].VAE)

        self.generate_samples(local_vaes)



    # 本地上传特征，用特征进行A,B蒸馏
    def feature_distillation(self):
        pass

    def train_clients(self):

        for i in range(self.task_num * self.global_epoch):

            thisclients = [h for h in range(self.client_num )]

            if self.task_id != i // self.global_epoch:
                self.task_id = i // self.global_epoch
                # if self.args.data_name=='office_home':
                #     datas,mask = self.client_data.random_split(domain=self.task_id)
                #     for j in range(self.client_num):
                #         self.clients[j].get_data_office_home(self.task_id,datas[j],mask[j])

            for j in self.clients:
                j.update_data(round=i, args=self.args)

            print(f"--------round {i},task number {i // self.global_epoch}-----------")

            for j in thisclients:
                self.clients[j].train(i)

            print('Server aggregation Compelte, results are ()：')

            self.one_by_one_distillation(thisclients)


            # self.fed_avg(thisclients)
            # self.evaluate_global()
            print('Server aggregation Compelte, results are ()：')
            # for j in thisclients:
            #     self.clients[j].get_global_LoRA(self.global_A,self.global_B)




    def generate_samples(self,localvaes):
        samples = []
        for i in range(self.pseudo_samples):
            noise = torch.tensor(np.random.uniform(-1, 1, [1, self.laten_size]).astype(np.float32), dtype=torch.float32)
            noise = noise.to(self.device)
            for j in localvaes:
                with torch.no_grad():
                    sample = j.generate(noise)
                samples.append(sample)

        trainloader = DataLoader(samples,batch_size=self.batch_size,shuffle=True)
        return trainloader


    def one_by_one_distillation(self, chosen_clients):
        local_As = [copy.deepcopy(self.clients[i].local_model.A_generators) for i in chosen_clients]
        local_Bs = [copy.deepcopy(self.clients[i].local_model.B_generators) for i in chosen_clients]
        local_bfs = []

        for i in chosen_clients:
            local_bfs.extend(self.clients[i].result)

        distill_data = MyTensorDataset(local_bfs)

        data_loader = DataLoader(distill_data,batch_size=self.batch_size,shuffle=True)


        for i in chosen_clients:
            student_A = local_As[i]
            student_B = local_Bs[i]

            optimizer1 = torch.optim.Adam(student_A.parameters(), lr=0.00001, weight_decay=1e-03)
            optimizer2 = torch.optim.Adam(student_B.parameters(), lr=0.00001, weight_decay=1e-03)

            student_A.to(self.device)
            student_B.to(self.device)

            kdloss1 = nn.MSELoss().to(self.device)
            kdloss2 = nn.MSELoss().to(self.device)

            old_model_A = copy.deepcopy(student_A)
            old_model_B = copy.deepcopy(student_B)

            for epoch in range(50):
                for features in data_loader:

                    features = features.to(self.device)
                    A, B = student_A(features),student_B(features)

                    As = []
                    Bs = []
                    with torch.no_grad():
                        for localmodel in [item for item in chosen_clients if item != i]:
                            a = local_As[localmodel](features)
                            b = local_Bs[localmodel](features)
                            As.append(a.to(self.device))
                            Bs.append(b.to(self.device))

                    As = torch.cat(As, dim=0).mean(dim=0)
                    Bs = torch.cat(Bs, dim=0).mean(dim=0)

                    loss = kdloss1(A,As)
                    reg_loss = 0.0
                    for p_new, p_old in zip(student_A.parameters(), old_model_A.parameters()):
                        reg_loss += torch.norm(p_new - p_old, p=2) ** 2

                    loss = 0.2*loss + reg_loss
                    optimizer1.zero_grad()
                    loss.backward()
                    optimizer1.step()

                    loss2 = kdloss2(B,Bs)
                    reg_loss1 = 0.0
                    for p_new, p_old in zip(student_B.parameters(), old_model_B.parameters()):
                        reg_loss1 += torch.norm(p_new - p_old, p=2) ** 2
                    loss2 = 0.2*loss2 + reg_loss1
                    optimizer2.zero_grad()
                    loss2.backward()
                    optimizer2.step()

            self.clients[i].get_global_LoRA(student_A,student_B)


    def start(self):
        self.init_client()
        self.train_clients()
