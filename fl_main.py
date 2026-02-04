import argparse

import random

import numpy as np
import torch
from torch import nn
from torch.autograd import Variable
from torch.backends import cudnn



from timm.models import create_model
import warnings

from torch.utils.data import random_split, DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from data.cifar100_subset_spliter import cifar100_Data_Spliter
from data.cub200_subset_spliter import CUB200_spliter
from data.imagenet_r_subset_spliter import ImagenetR_spliter
from models.client import Client
from models.server import Server_DF
from no_use.myNetwork_v1 import myNetwork
import heapq
from collections import defaultdict
from models.vision_transformer import VisionTransformer


warnings.filterwarnings("ignore")
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='deeplake')


def main(args):
    warnings.filterwarnings("ignore")
    warnings.filterwarnings('ignore', category=UserWarning)
    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    pretrained_cfg = create_model(args.model).default_cfg
    pretrained_cfg['file']='pretrain_model/ViT-B_16.npz'
    cudnn.benchmark = True

    args.nb_classes =200

    print(f"Creating original model: {args.model}")
    original_model = create_model(
        args.model,
        pretrained=True,
        pretrained_cfg=pretrained_cfg,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        drop_block_rate=None,
        # pretrained_cfg_overlay=dict(file='pretrain_model/pytorch_model.bin')
        # checkpoint_path='pretrain_model/original_model.pth'
    )


    if args.freeze:
        # all parameters are frozen for original vit model
        for n, p in original_model.named_parameters():
            p.requires_grad = False

    # traindata, class_mask = cifar100_Data_Spliter(5, 5, 15, 224).random_split()

    traindata, class_mask = ImagenetR_spliter(5, 5, 40, 224).random_split()


    # my_client = Client(0, original_model, 1, traindata[0], args.local_epoch, args.batch_size, args.lr, args.device, class_mask[0], args)
    #
    #
    #
    # for i in range(5):
    #     my_client.get_data(i)
    #     my_client.train()
    #     my_client.store_buffer()


    # ,id,origin_model,client_num,task_num,subset,class_mask,lr,global_epoch,local_epoch,batch_size,device,method,args
    myserver = Server_DF(0,original_model, args.client_num, args.task_num, traindata, class_mask, args.lr, args.global_epoch, args.local_epoch, args.batch_size, args.device, args.method, args)
    myserver.start()































if __name__ == '__main__':
    parser = argparse.ArgumentParser('FedMGP training and evaluation configs')

    config = 'cifar100_delay'

    subparser = parser.add_subparsers(dest='subparser_name')

    config_parser=None
    if config == 'cifar100_delay':
        from config.cifar100_delay import get_args_parser
        config_parser = subparser.add_parser('cifar100_delay', help='Split-CIFAR100 Delay configs')
    elif config =='five_datasets_delay':
        from config.five_datasets_delay import get_args_parser
        config_parser = subparser.add_parser('five_datasets_delay', help='5datasets delay configs')
    else:
        from config.five_datasets_delay import get_args_parser
        config_parser = subparser.add_parser('five_datasets_delay', help='5datasets delay configs')

    get_args_parser(config_parser)

    args = parser.parse_args()


    main(args)