import time
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import random_split, DataLoader
from tqdm import tqdm

from data.buffer_dataset import BufferDataset
from models.VAE import VAE
from models.local_model import L_S_network
from torch.autograd import Variable
from torch.backends import cudnn

from utils_data import build_transform


class Client(object):

    def __init__(self, id, vit, task_per_global_epoch, subset, local_epoch, batch_size, lr, device, class_mask, model,args):
        self.id = id
        self.vit = vit


        self.task_id = -1
        self.task_per_global_epoch = task_per_global_epoch

        self.test_loader = []
        # subset应该是一个【】，其中包含了num_task个数据以及类别，以[[(类别)：[数据]]，{}]的形式保存
        self.train_data = subset
        self.local_epoch = local_epoch
        self.batch_size = batch_size
        self.lr = lr
        self.device = device
        self.nb_classes = args.nb_classes


        self.class_mask = class_mask

        self.local_model = L_S_network(vit,r=8, alpha=16, dropout=0.05,index =[3])



        self.buffer_data = None
        self.external_buffer_feature = None
        self.args = args

    def get_data(self,task_id):
        # print(task_id)
        # print(self.class_mask)
        self.train_dataset = self.train_data[task_id]
        self.current_class = self.class_mask[task_id]
        print(f'{self.id} client，{task_id} task has {len(self.current_class)} classes:{self.current_class}')
        trainset = self.train_dataset
        traindata, testdata = random_split(trainset,
                                           [int(len(trainset) * 0.7), len(trainset) - int(len(trainset) * 0.7)])
        self.test_loader.append(testdata)

        self.traindata = traindata

        self.task_id =task_id

    def update_data(self,round,args):
        ###train###
        # 判断是否要更新数据
        task = round // self.task_per_global_epoch
        if self.task_id != task:
            self.get_data(task)
            self.task_id = task


    def train(self,round):

        self.vit.to(self.device)
        self.local_model.to(self.device)

        train_loader = DataLoader(self.traindata, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.local_model.parameters(), lr=0.0012, weight_decay=1e-03)
        criterion = torch.nn.CrossEntropyLoss().to(self.device)

        buffer_loader = []
        if self.buffer_data is not None:
            for i in range(len(self.buffer_data)):
                buffer_loader.append(DataLoader(self.buffer_data[i], batch_size=self.batch_size, shuffle=True))
            KDLoss = nn.MSELoss()
        print(len(buffer_loader))
        for epoch in tqdm(range(self.local_epoch)):
            for iteration, (input, target,_) in enumerate(train_loader):
                input, target = Variable(input, requires_grad=False).to(self.device, non_blocking=True), target.long().to(
                    self.device,
                    non_blocking=True)
                # input走一遍获得cls——token
                _,A,B = self.local_model.generate(input)
                output = self.local_model(input)


                logits = output

                # 加了class_mask
                mask = self.class_mask[self.task_id]

                not_mask = np.setdiff1d(np.arange(self.nb_classes), mask)
                not_mask = torch.tensor(not_mask, dtype=torch.int64).to(self.device)
                logits = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))

                # print(target.shape)
                # print(logits.shape)
                loss = criterion(logits, target)  # base criterion (CrossEntropyLoss)

                reg_loss = 0.

                reg_loss += (A ** 2).mean() + (B ** 2).mean()

                # if iteration %10==0:
                #     print(loss,reg_loss)

                loss = loss + reg_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), 1)
                optimizer.step()

            if self.buffer_data is not None:

                for h in range(len(buffer_loader)):
                    for iteration, (input, target,indx) in enumerate(buffer_loader[h]):
                        input, target = Variable(input, requires_grad=False).to('cuda',non_blocking=True), target.long().to('cuda',non_blocking=True)

                        with torch.no_grad():
                            p_f, p_A, p_B = self.local_model.buffer_forword(input)

                        features,A_s,B_s = self.local_model.generate(input)

                        output = self.local_model(input)

                        logits = output

                        # 加了class_mask
                        mask = self.class_mask[h]
                        not_mask = np.setdiff1d(np.arange(self.nb_classes), mask)
                        not_mask = torch.tensor(not_mask, dtype=torch.int64).to('cuda')
                        logits = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))

                        loss = criterion(logits, target)  # base criterion (CrossEntropyLoss)

                        kdloss = KDLoss(p_f, features) + KDLoss(p_A, A_s) + KDLoss(p_B, B_s)

                        reg_loss = 0.

                        reg_loss += (A_s ** 2).mean() + (B_s ** 2).mean()

                        # if iteration %10==0:
                        #     print(loss,reg_loss)

                        loss = reg_loss + kdloss + loss
                        torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), 1)

                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()


        self.store_buffer(round)

        if (round + 1) % self.task_per_global_epoch == 0:
            self.local_model.save_previous_model()

        for i in range(self.task_id+1):
            print(self.evaluate(i))









    # 存数据进buffer
    def store_buffer(self,rounds):

        self.train_dataset.switch_target_transform()


        train_loader = DataLoader(self.traindata, batch_size=self.batch_size, shuffle=True)

        max_num = 20  # 每类最多保留多少个样本

        # 每类的缓存：{label -> [(loss, index, label, data)]}
        buffer_per_class = defaultdict(list)

        for iteration, (input, target,ind) in enumerate(train_loader):
            input, target = Variable(input, requires_grad=False).to('cuda', non_blocking=True), target.long().to('cuda',non_blocking=True)

            with torch.no_grad():
                features, A_s, B_s = self.local_model.generate(input)
                output = self.local_model(input)
                logits = output

                # 加了class_mask
                mask = self.class_mask[self.task_id]

                not_mask = np.setdiff1d(np.arange(200), mask)
                not_mask = torch.tensor(not_mask, dtype=torch.int64).to('cuda')
                logits = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))

                batch_losses = nn.functional.cross_entropy(logits, target, reduction='none')  # (B,)

                for i in range(len(ind)):
                    lbl = target[i].item()
                    idx = ind[i].item()

                    feature = features[i]

                    lss = batch_losses [i].item()

                    buffer = buffer_per_class[lbl]

                    if len(buffer) < max_num:
                        buffer.append((lss, idx, feature))
                    else:
                        max_idx = max(range(len(buffer)), key=lambda j: buffer[j][0])
                        if lss < buffer[max_idx][0]:
                            buffer[max_idx] = (lss, idx, feature)

        buffer_index_per_class = {}
        buffer_label_per_class = {}

        buffer_features = []

        for lbl, samples in buffer_per_class.items():
            indices = [idx for (_, idx,feature) in samples]
            labels = [lbl] * len(indices)
            buffer_index_per_class[lbl] = indices
            buffer_label_per_class[lbl] = labels

            features = [feature for (_, _, feature) in samples]
            buffer_features.extend(features)

        flat_index = []
        flat_label = []

        for lbl in buffer_index_per_class:
            flat_index += buffer_index_per_class[lbl]
            flat_label += buffer_label_per_class[lbl]




        self.buffer_feature = buffer_features


        # 1
        # print(rounds+1)
        # print(self.task_per_global_epoch)
        # print((rounds+1) % self.task_per_global_epoch)
        if (rounds+1) % self.task_per_global_epoch == 0:

            # 第一个任务新建，else就扩张
            if self.buffer_data == None:
                self.buffer_data = [BufferDataset(self.train_dataset,flat_index,build_transform(True,224))]
            else:
                self.buffer_data.append(BufferDataset(self.train_dataset,flat_index,build_transform(True,224)))



            if self.external_buffer_feature == None:
                self.external_buffer_feature = self.buffer_feature
            else:
                self.external_buffer_feature.extend(self.buffer_feature)




        self.train_dataset.switch_train_transform()

        self.mix_now_previous_features(rounds)


    def get_local_buffer_features(self):

        return torch.stack(self.buffer_feature)


    def mix_now_previous_features(self,rounds):


        result = None

        if (rounds + 1) % self.task_per_global_epoch == 0:
            result = self.external_buffer_feature
        else:
            if self.external_buffer_feature == None:
                result = self.buffer_feature
            else:
                result = self.external_buffer_feature + self.buffer_feature


        self.result = result









    def evaluate(self, task=0):
        self.train_data[task].switch_target_transform()
        correct = 0
        total = 0
        test_loader = DataLoader(self.test_loader[task],batch_size=16,shuffle=True)
        for iteration, (input, target,_) in enumerate(test_loader):
            input = input.to('cuda', non_blocking=True)
            target = target.to('cuda', non_blocking=True)

            with torch.no_grad():
                self.local_model.generate(input)
                output = self.local_model(input)
                logits = output

                mask = self.class_mask[task]

                not_mask = np.setdiff1d(np.arange(self.nb_classes), mask)
                not_mask = torch.tensor(not_mask, dtype=torch.int64).to('cuda')
                logits = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))

            predicts = torch.softmax(logits, dim=1).cpu()
            predicted_class = torch.argmax(predicts, dim=1)

            correct += (predicted_class == target.cpu()).sum()
            total += len(target)

        acc = 100 * correct / total

        self.train_data[task].switch_train_transform()

        return float(acc)



    def get_global_LoRA(self,A,B):
        self.local_model.set_A_B_generators(A,B)

        # # fine-tuning
        # self.vit.to(self.device)
        # self.local_model.to(self.device)
        #
        # train_loader = DataLoader(self.traindata, batch_size=self.batch_size, shuffle=True)
        # optimizer = torch.optim.Adam(self.local_model.parameters(), lr=0.0012, weight_decay=1e-03)
        # criterion = torch.nn.CrossEntropyLoss().to(self.device)
        #
        # buffer_loader = []
        # if self.buffer_data is not None:
        #     for i in range(len(self.buffer_data)):
        #         buffer_loader.append(DataLoader(self.buffer_data[i], batch_size=self.batch_size, shuffle=True))
        #     KDLoss = nn.MSELoss()
        #
        # for epoch in range(1):
        #     for iteration, (input, target, _) in enumerate(train_loader):
        #         input, target = Variable(input, requires_grad=False).to(self.device,
        #                                                                 non_blocking=True), target.long().to(
        #             self.device,
        #             non_blocking=True)
        #         # input走一遍获得cls——token
        #         _, A, B = self.local_model.generate(input)
        #         output = self.local_model(input)
        #
        #         logits = output
        #
        #         # 加了class_mask
        #         mask = self.class_mask[self.task_id]
        #
        #         not_mask = np.setdiff1d(np.arange(self.nb_classes), mask)
        #         not_mask = torch.tensor(not_mask, dtype=torch.int64).to(self.device)
        #         logits = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))
        #
        #         # print(target.shape)
        #         # print(logits.shape)
        #         loss = criterion(logits, target)  # base criterion (CrossEntropyLoss)
        #
        #         reg_loss = 0.
        #
        #         reg_loss += (A ** 2).mean() + (B ** 2).mean()
        #
        #         # if iteration %10==0:
        #         #     print(loss,reg_loss)
        #
        #         loss = loss + reg_loss
        #
        #         optimizer.zero_grad()
        #         loss.backward()
        #         torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), 0.5)
        #         optimizer.step()
        #
        #     if self.buffer_data is not None:
        #
        #         for h in range(len(buffer_loader)):
        #             for iteration, (input, target, indx) in enumerate(buffer_loader[h]):
        #                 input, target = Variable(input, requires_grad=False).to('cuda',
        #                                                                         non_blocking=True), target.long().to(
        #                     'cuda', non_blocking=True)
        #
        #                 with torch.no_grad():
        #                     p_f, p_A, p_B = self.local_model.buffer_forword(input)
        #
        #                 features, A_s, B_s = self.local_model.generate(input)
        #
        #                 output = self.local_model(input)
        #
        #                 logits = output
        #
        #                 # 加了class_mask
        #                 mask = self.class_mask[h]
        #                 not_mask = np.setdiff1d(np.arange(self.nb_classes), mask)
        #                 not_mask = torch.tensor(not_mask, dtype=torch.int64).to('cuda')
        #                 logits = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))
        #
        #                 loss = criterion(logits, target)  # base criterion (CrossEntropyLoss)
        #
        #                 kdloss = KDLoss(p_f, features) + KDLoss(p_A, A_s) + KDLoss(p_B, B_s)
        #
        #                 reg_loss = 0.
        #
        #                 reg_loss += (A_s ** 2).mean() + (B_s ** 2).mean()
        #
        #                 # if iteration %10==0:
        #                 #     print(loss,reg_loss)
        #
        #                 loss = reg_loss + kdloss + loss
        #
        #                 optimizer.zero_grad()
        #                 loss.backward()
        #                 optimizer.step()

        for i in range(self.task_id + 1):
            print(self.evaluate(i))



        print('----------------------')

