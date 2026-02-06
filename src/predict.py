#!/usr/bin/env python3.6
"""Calculates predictions on the validation dataset, using CNN models specified
in src/cnn_models_paths.txt and logistic regression models specified in
src/lr_models_paths.txt.

Usage:
  predict.py <valid_paths_csv> <output_dir>
  predict.py (-h | --help)

General options:
  -h --help          Show this screen.

Arguments:
  <valid_paths_csv>  csv file listing paths to validation set, which needs to
                     be in a specific order - an example is provided as
                     valid-paths.csv in the root of the project
                     e.g. 'valid-paths.csv'
  <output_dir>       Directory where predictions are saved as a 3-column csv
                     file (with no header), where each column contains a
                     prediction for abnormality, ACL tear, and meniscal tear,
                     in that order
                     e.g. 'out_dir'
"""

import os
import sys
import csv
from PIL import Image
from tqdm import tqdm
from docopt import docopt

import torch
import numpy as np
import pandas as pd
import joblib
from torchvision import transforms

from model import MRNet
from utils import preprocess_data


def main(valid_paths_csv, output_dir):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    input_files_df = pd.read_csv(valid_paths_csv, header=None)  # valid_paths_csv is a single column, no header file.
    cnn_models_paths = 'src/cnn_models_paths.txt'
    lr_models_paths = 'src/lr_models_paths.txt'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_file = f'{output_dir}/predictions.csv'

    if os.path.exists(output_file):
        os.rename(output_file, f'{output_file}.back')
        print(f'!! {output_file} already exists, renamed to {output_file}.bak')

    # Load MRNet models
    print(f'Loading CNN models listed in {cnn_models_paths}...')

    cnn_models_paths = [line.rstrip('\n') for line in open(cnn_models_paths, 'r')]  #cnn_models_paths is a list of (9,)
    #   open(cnn_models_paths, 'r') does not return a list. It returns a File Object: it is a stream. 
    ##  It doesn't load the entire file into memory at once. It essentially holds a "file pointer" and 
    ##  knows how to fetch the next chunk of data from the SSD.
    ##  It is a file stream object (iterator) that opens the file for reading, allowing line-by-line 
    ##  access without loading everything into memory.

    abnormal_mrnets =[]
    acl_mrnets = []
    meniscus_mrnets = []

    for i, mrnet_path in enumerate(cnn_models_paths):
        model = MRNet().to(device)
        checkpoint = torch.load(mrnet_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])

        if i < 3:
            abnormal_mrnets.append(model)   # abnormal_mrnets: (3,)
        elif i >= 3 and i < 6:
            acl_mrnets.append(model)
        else:
            meniscus_mrnets.append(model)

    mrnets = [abnormal_mrnets, acl_mrnets, meniscus_mrnets] # mrnets is of (3,3)

    # Load logistic regression models
    print(f'Loading logistic regression models listed in {lr_models_paths}...')

    lr_models_paths = [line.rstrip('\n') for line in open(lr_models_paths, 'r')]
    lrs = [joblib.load(lr_path) for lr_path in lr_models_paths]
    # PyTorch (.pt) loads only weights into a manually created model "skeleton." 
    # Joblib (.pkl) serializes the entire object, automatically reconstructing the structure and data in one step during loading.

    # Parse input, 3 rows at a time (i.e. per case)

    npy_paths = [row.values[0] for _, row in input_files_df.iterrows()]     #  input_files_df: pandas dataframe without header, with only one row.
                                                                            ## input_files)df.iterrows() return (index ,pandas series object).
                                                                            ## row.values: convert pandas series object to numpy narray.
                                                                            ## row.values[0]: take the 1st value of the numpy narray.
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor()
    ])

    print(f'Generating predictions per case...')
    print(f'Predictions will be saved as {output_file}')

    for i in tqdm(range(0, len(npy_paths), 3)):
        case_paths = [npy_paths[i], npy_paths[i+1], npy_paths[i+2]]     #case_paths: for one patient, three files: axial, coronal, sagittal

        data = []

        for case_path in case_paths:
            series = preprocess_data(case_path, transform)  # series: (S,3,H,W)
            data.append(series.unsqueeze(0).to(device))     # series.unsqueeze(0): (1,S,3,H,W)
        
        # data in the end is of (3,S,3,H,W) where 3 is the number of three views in  1 patient MRI valid dataset.

        # Make predictions per case

        case_preds = []

        for i, mrnet in enumerate(mrnets):  # For each condition (mrnet)
            # Based on each plane (data)
            sagittal_pred = mrnet[0](data[0]).detach().cpu().item()
            coronal_pred = mrnet[1](data[1]).detach().cpu().item()
            axial_pred = mrnet[2](data[2]).detach().cpu().item()

            # Combine predictions to make a final prediction

            X = [[axial_pred, coronal_pred, sagittal_pred]]     # X is of (1,3)
            case_preds.append(np.float64(lrs[i].predict_proba(X)[:,1]))     #  lrs[i].predict_proba(X) returns (1,2) because X is just one Patient. 
                                                                            ## it returns [[negative, postive]]
                                                                            ## lrs[i].predict_proba(X)[:,1] keeps the 1st dimesion(row) and 
                                                                            ## collapsed the 2nd dimension(column), and returns (1,)
                                                                            ## np.float64(lrs[i].predict_proba(X)[:,1]) returns (), a scalar 
                                                                            ## case_preds is create for each patients, so each case_preds in the end
                                                                            ## is of (3,)
        # Write to output csv - append if it exists already

        with open(output_file, 'a+') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(case_preds)

        # in the end output_file is of (N, 3) where N is the number of patients in valid dataset.

if __name__ == '__main__':
    arguments = docopt(__doc__)

    print('Parsing arguments...')

    main(arguments['<valid_paths_csv>'],
         arguments['<output_dir>'])
