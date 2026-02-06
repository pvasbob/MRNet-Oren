#!/usr/bin/env python3.6

import torch
import torch.nn as nn
from torchvision import models


class MRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.alexnet = models.alexnet(pretrained=True).features     # with pretrained weights
        self.fc = nn.Linear(256, 1)     #

        self.avg_pool = nn.AvgPool2d(kernel_size=7, stride=None, padding=0) # D_out = [D_int + 2*padding - kernel]/stride + 1
                                                                            # D_out = [    7 + 2*0        -     7]/stride + 1 = 1
        self.dropout = nn.Dropout(p=0.5)        # randomly deactivate  50% of the neurons, effectively preventing                                 
                                                ## overfitting. Acts as a form of "ensemble learning"
    @property
    def features(self):
        return self.alexnet

    @property
    def classifier(self):
        return self.fc

    def forward(self, batch):                   # code: model.forward(data)     --> what python does: MRNet.forward(model, data)
        batch_out = torch.tensor([]).to(batch.device)   # batch: [N, S, C, H, W] 
                                                        ## N: Number of different patients.  S: Depth of MRI   C: Channel, 3 
        for series in batch:                            # series: [S, C, H, W] 
            out = torch.tensor([]).to(batch.device)
            for image in series:                        # image: [C, H, W]
                out = torch.cat((out, self.features(image.unsqueeze(0))), 0)    # image.unsqueeze(0): [1, C, H, W]
                                                # self.feagures(image.unsqueeze(0)): [1, 256, 7, 7] 
                                                # out: [S, 256, 7, 7] in the end of the for image in series loop.
            out = self.avg_pool(out).squeeze()  # self.avg_pool(out): [S, 256, 1, 1]    out on leftside: [S, 256]  
            out = out.max(dim=0, keepdim=True)[0].squeeze()     # dim = 0: collapse the S dimension.   out.max(dim=0, keepdim=True):(values,indices) 
                                                                ## values: [1, 256]         indices: [1, 256] which slices the maximum come from
                                                                ## out.max(dim=0, keepdim=True)[0]: [1, 256] 
                                                                ## out.max(dim=0, keepdim=True)[0].squeeze(): [256] 
            out = self.classifier(self.dropout(out))            # out on rightside: (256,)  out on leftside: (1,) 

            batch_out = torch.cat((batch_out, out), 0)          # batch_out: (N,)   
                                                                ## batch_out = [0.12, 0.45, 0.08, 0.91, 0.33]  NOT [[0.12, 0.45, 0.08, 0.91, 0.33]]

        return batch_out    # input: batch: (N,S,C,W,H)     # retturn batch_out: (N,)


# number of dimensions of a tensor, or rank, generally stays the same for CNN functions in Pytorch: Pytorch is a rank consistent library. 

# 
##  patient_A_features = torch.tensor([[1.0, 2.0, 3.0]])
##  patient_B_features = torch.tensor([[4.0, 5.0, 6.0]])
##  vertical = torch.cat((patient_A_features, patient_B_features), dim=0)       --> shape: [2, 3]
##  horizontal = torch.cat((patient_A_features, patient_B_features), dim=1)     --> shape: [1, 6]

#   The Column Vector: [N, 1]           [[25],[25],[25],[25]]
#   The Row Vector:    [1, N]           [[25, 25, 25, 25]]

#   1D tensor, vector:      [25, 25, 25, 25]    --> shape: [4] 
#   2D tensor, row vector:  [[25, 25, 25, 25]]  --> shape: [1, 4]