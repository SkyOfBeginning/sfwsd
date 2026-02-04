import copy

import numpy as np
from torch import nn
import torch
from models.ResNet_18_PASS import ResNet_18


class L_S_network(nn.Module):

    def __init__(self, vit, r=4, alpha=16, dropout=0.0,index =[2,3],model='resnet18'):
        super().__init__()

        if model == 'resnet18':
            self.resnet = ResNet_18(200)
        elif model == 'mobilenetV3':
            pass
        elif model == 'resnext':
            pass
        elif model == 'densenet':
            pass
        else:
            self.resnet = ResNet_18(200)
        self.r = r
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout)
        self.vit = vit


        self.head = nn.Sequential(nn.Linear(vit.embed_dim, 512),
                                  nn.ReLU(),
                                  nn.Linear(512, 200))


        self.index = index
        self.lens = len(index)

        self.A_generators = nn.ModuleList()
        self.B_generators = nn.ModuleList()


        orig_linear = self.vit.blocks[0].attn.qkv
        self.orig = orig_linear

        # for i in range(self.lens):
        #     self.A_generators.append(nn.Sequential(
        #                         nn.Linear(512, 1024),
        #                         nn.Dropout(dropout),
        #                         nn.Linear(1024, r * orig_linear.in_features),
        #                         nn.Dropout(dropout)))
        #
        #     self.B_generators.append(nn.Sequential(nn.Sequential(
        #                         nn.Linear(512, 1024),
        #                         nn.Dropout(dropout),
        #                         nn.Linear(1024, r * orig_linear.out_features),
        #                         nn.Dropout(dropout))))

        # self.A_generators = nn.Sequential(
        #                         nn.Linear(512, 1024),
        #                         nn.Dropout(dropout),
        #                         nn.Linear(1024, r * orig_linear.in_features),
        #                         nn.Dropout(dropout))
        #
        # self.B_generators = nn.Sequential(
        #                         nn.Linear(512, 1024),
        #                         nn.Dropout(dropout),
        #                         nn.Linear(1024, r * orig_linear.out_features),
        #                         nn.Dropout(dropout))

        self.A_generators = nn.Sequential(
            nn.Linear(512, r * orig_linear.in_features),
            nn.Dropout(dropout))

        self.B_generators = nn.Sequential(
            nn.Linear(512, r * orig_linear.out_features),
            nn.Dropout(dropout))

        self.scaling = alpha / r


    def generate(self, image_input):
        features = self.resnet(image_input)  # (batch, 512)


        # self.A_s = []
        # self.B_s = []
        #
        # for i in range(self.lens):
        #     self.A_s.append(self.A_generators[i](features).view(-1, self.r, self.orig.in_features))
        #     self.B_s.append(self.B_generators[i](features).view(-1, self.orig.out_features, self.r))

        self.A_s = self.A_generators(features).view(-1, self.r, self.orig.in_features)
        self.B_s = self.B_generators(features).view(-1, self.orig.out_features, self.r)

        return features,self.A_s, self.B_s


    def forward(self, x):

        x = self.vit.forward_features_with_LoRA(x,self.A_s,self.B_s,self.index,self.scaling)

        x = self.head(x)

        return x


    def save_previous_model(self):
        self.previous_res = copy.deepcopy(self.resnet)
        self.generate_parameters_1_previous = copy.deepcopy(self.A_generators)
        self.generate_parameters_2_previous = copy.deepcopy(self.B_generators)


    def buffer_forword(self,x):
        A_s = []
        B_s = []
        with torch.no_grad():
            previous_features = self.previous_res(x)
            A_s= self.generate_parameters_1_previous(previous_features).view(-1, self.r, self.orig.in_features)
            B_s= self.generate_parameters_2_previous(previous_features).view(-1, self.orig.out_features, self.r)

        return previous_features, A_s, B_s




    def set_A_B_generators(self,global_A,global_B):
        self.A_generators = global_A
        self.B_generators = global_B


