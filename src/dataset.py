import os
from glob import glob
from PIL import Image

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms

from utils import preprocess_data


class MRNetDataset(Dataset):    # no distinguish between 'train'/'valid'. Same. 
    def __init__(self, dataset_dir, labels_path, plane, transform=None, device=None):
        self.case_paths = sorted(glob(f'{dataset_dir}/{plane}/**.npy'))     # find everyfile that ends in .npy, sorted, abnormal-acl-meniscus 
                                                                            # in order.     glob() return: (N,)     sorted() return:(N,)
        self.labels_df = pd.read_csv(labels_path)   # 2D pandas df, with automatic index and specified header as column.   
        self.transform = transform
        self.window = 7     # in degree of angle, used for image augmentation: image rotation randomly among [-7, 7].
        self.device = device
        if self.device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def __len__(self):
        return len(self.case_paths)     # return N, not N*3, becuase the constructor is plane specified. 

    def __getitem__(self, idx):
        case_path = self.case_paths[idx]    
        series = preprocess_data(case_path, self.transform)

        case_id = int(os.path.splitext(os.path.basename(case_path))[0]) #splittext():   part 0: everything before the last doe.  
                                                                        ##splittext():  part 1: the dot itself and everything after it. 
        case_row = self.labels_df[self.labels_df.case == case_id]       # pick out the row which has the same case_id as idx represents.
                                        # case_row:   pandas dataframe, 2D with index and headers 
                                        ##            index     case    abnormal    acl     meniscus
                                        ##                2        1           0      1            0
                                        ##               45        1           0      1            1
                                        ##              109        1           1      1            1    
        diagnoses = case_row.values[0,1:].astype(np.float32)            # input only has one row. Drop the 0th column and keep the rest
                                        # case_row.value:  raw 2D numpy array stripped of index and headers:  [[1,0,1,0],[1,0,1,1], [1,1,1,1]]
                                        #  Syntax                     result        shape   rank
                                        ## case_row.values	        [[1, 0, 1, 0]]	(1, 4)	2
                                        ## case_row.values[0, 1:]	[0, 1, 0]	    (3,)	1
        labels = torch.tensor(diagnoses)

        return (series, labels)         # return the processed MRI data and its corresponding label. series here is a big chunk data.


def make_dataset(data_dir, dataset_type, plane, device=None):   #   make_dataste function only cares about dataset_type and plane, 
    if device is None:                                          ##  which is, 'train'/'valid', 'axial'/'coronal'/'sagittal', so the 
        device = 'cuda' if torch.cuda.is_available() else 'cpu' ##  dataset contains abnormal+acl+meniscus

    dataset_dir = f'{data_dir}/{dataset_type}'
    labels_path = f'{data_dir}/{dataset_type}_labels.csv'

    if dataset_type == 'train':
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(25, translate=(0.1, 0.1)),
            transforms.ToTensor()
        ])
    elif dataset_type == 'valid':
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor()
        ])
    else:
        raise ValueError('Dataset needs to be train or valid.')

    dataset = MRNetDataset(dataset_dir, labels_path, plane, transform=transform, device=device)
    # The dataset object is currently just a "bookkeeper." It knows where the files are and what the rules for transformation are.

    # the dataset does not load all the heavy MRI volumes, it is an Metadata object which does lazy loading. 
    return dataset



#   Rank	    Example	    Shape           Notation	Why?
##  Rank 0      (Scalar)	25	            ()	        No dimensions.
##  Rank 1      (Vector)	[10, 20, 30]	(3,)	    One dimension of length 3. The comma identifies it as a tuple.
##  Rank 2      (Matrix)	[[10, 20, 30]]	(1, 3)	    Two dimensions. No trailing comma needed because the presence of two numbers already identifies it as a tuple.


#   Data Structure	        Rank	    Shape	Mental Model
##  [1, 2, 3]	            1	        (3,)	A single line (Vector).
##  [[1, 2, 3]]	            2	        (1, 3)	A table with 1 row and 3 columns.
##  [[1, 2, 3], [4, 5, 6]]	2	        (2, 3)	A table with 2 rows and 3 columns.

#   In NumPy and PyTorch, Rank 1 vectors strictly use the (n,) notation.
##  There is no such thing as a ( , n) shape. If you try to write that in Python code, you will get a SyntaxError.