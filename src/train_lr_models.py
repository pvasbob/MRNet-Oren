#!/usr/bin/env python3.6
"""Trains logistic regression models for abnormalities, ACL tears and meniscal
tears, by combine predictions from CNN models.

Usage:
  train_lr_models.py <data_dir> <models_dir>
  train_lr_models.py (-h | --help)

General options:
  -h --help         Show this screen.

Arguments:
  <data_dir>        Path to a directory where the data lives e.g. 'MRNet-v1.0'
  <models_dir>      Directory where CNN models are saved e.g. 'models/2019-06-24_04-18'
"""

import sys
from glob import glob
from tqdm import tqdm
from docopt import docopt

import torch
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
import joblib

from model import MRNet
from data_loader import make_data_loader


def main(data_dir, models_dir):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    planes = ['axial', 'coronal', 'sagittal']
    conditions = ['abnormal', 'acl', 'meniscus']

    models = []

    print(f'Loading best CNN models from {models_dir}...')

    for condition in conditions:
        models_per_condition = []
        for plane in planes:
            checkpoint_pattern = glob(f'{models_dir}/*{plane}*{condition}*.pt') # get all the .pt file which fit in the pattern.
            checkpoint_path = sorted(checkpoint_pattern)[-1]    # sorted, and pick the last one, which is the min losss one. 
            checkpoint = torch.load(checkpoint_path, map_location=device)

            model = MRNet().to(device)
            model.load_state_dict(checkpoint['state_dict'])
            models_per_condition.append(model)  # models_per_condition: (3,) contains three models for three view orientations.

        models.append(models_per_condition) # models: (3,3) 

    print(f'Creating data loaders...')

    axial_loader = make_data_loader(data_dir, 'train', 'axial')
    coronal_loader = make_data_loader(data_dir, 'train', 'coronal')
    sagittal_loader = make_data_loader(data_dir, 'train', 'sagittal')

    print(f'Collecting predictions on train dataset from the models...')

    ys = []
    Xs = [[],[],[]]  # Abnormal, ACL, Meniscus

    with tqdm(total=len(axial_loader)) as pbar:
        for (axial_inputs, labels), (coronal_inputs, _), (sagittal_inputs, _) in \
                zip(axial_loader, coronal_loader, sagittal_loader):     # axial_inputs: (1, S, 3, 224, 224)     labels: (1, 3)   
                    # axial_loader is a Pyhthon iterator, not a static tensor, but still we can think it as having the 
                    ## data structure of ((N, S, 3, 224, 224), (N, 3))
                    # zip preserve the rank of the item it yields but peels of one by one from the first dimension.

            axial_inputs, coronal_inputs, sagittal_inputs = \
                axial_inputs.to(device), coronal_inputs.to(device), sagittal_inputs.to(device)

            ys.append(labels[0].cpu().tolist())     # labels: (1, 3), labels[0]: (3,)
                                                    ## The [0] is hardcoded is a definitive signal that the first dimension of 
                                                    ## the item is '1'.

            for i, model in enumerate(models):
                axial_pred = model[0](axial_inputs).detach().cpu().item()
                coronal_pred = model[1](coronal_inputs).detach().cpu().item()
                sagittal_pred = model[2](sagittal_inputs).detach().cpu().item()

                X = [axial_pred, coronal_pred, sagittal_pred]   # X: (3,)
                Xs[i].append(X)     

            pbar.update(1)
    # by the end of the loop, Xs has shape of (3, N, 3), which is (#conditions, #Patients, #Orientations )
    # by the end of the loop, ys has shape of (N, 3)


    ys = np.asarray(ys).transpose()     # ys: (3, N)
    Xs = np.asarray(Xs)                 # Xs: (3, N, 3)

#   Variable    Need to Realize?    Reasonys
##  ys          Yes(High)           To access the .transpose() method to flip (N, 3) to (3, N).
##  Xs          Yes(Medium)         To satisfy the Scikit-Learn API and ensure contiguous memory for the solver. 

## The LogisticRegressionCV.fit(X, y) function is an optimized C++ engine. It expects X to be a contiguous block of memory. If you pass a bare Python list (the "pointer mess"), the library will internally call np.asarray() anyway. Realizing it explicitly makes your code more predictable.

    print(f'Training logistic regression models for each condition...')

    clfs = []

    for X, y in zip(Xs, ys):    # loop through 3 conditions. X:(N, 3)   y: (N,) 
        clf = LogisticRegressionCV(cv=5, random_state=0).fit(X, y)
        clfs.append(clf)    # clfs: (3,)    3 is the three conditions.

    for i, clf in enumerate(clfs):  # loop through three conditions.
        print(f'Cross validation score for {conditions[i]}: {clf.score(X, y):.3f}')     # a bug, X and y is from the last for loop, which
                                                                                        ## currently is for condition meniscus, and can not
                                                                                        ## be used for abnormal and acl. 
        clf_path = f'{models_dir}/lr_{conditions[i]}.pkl'
        joblib.dump(clf, clf_path)

    print(f'Logistic regression models saved to {models_dir}')


if __name__ == '__main__':
    arguments = docopt(__doc__)

    print('Parsing arguments...')

    main(arguments['<data_dir>'],
         arguments['<models_dir>'])


#  Python List: [1, 2, 3] (Elements are separated by commas).
## NumPy Array: [1 2 3] (Elements are separated by spaces, and there are no commas between them).

#   Python Structure	C++ Mental Model	                    Memory Style
##  [] (List)	        std::vector<void*>	                    Scattered (Heap-heavy)
##  np.func()	        float* arr = new float[N];	            Contiguous (System RAM)
##  torch.func()	    cudaMalloc((void**)&dev_ptr, size);	    Contiguous (VRAM/GPU)