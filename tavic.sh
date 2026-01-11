#!/bin/bash
seeds=(2022 41 42 100 200 1 2 2023 2024 2025)
# seeds=(2022)
# pyfile='./run_scholar_vic.py'
input1='data/20ng_v5'
input2='data/IMDb_v5'
input3='data/wiki_v5'

#20NG
# python run_scholar_vic_2.1.py $input1 --o output/TA/20ng/vic/bs110_sigUNK/K20 --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --batch-size 110 --topk 0 --emb-dim 1024 --n_inner 40 --TeachAug 1 --unk 1 -k 20
# python test_npmi_vic.py 20ng --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --o output/TA/20ng/vic/bs110_sigUNK/K20 --topk 0 -k 20
# find ./output/TA/20ng/vic/bs110_sigUNK_re -type f -size +55M -delete

# python run_scholar_vic_2.1.py $input1 --o output/TA/20ng/vic/bs110_sigUNK/noGELU/K200/a02 --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --batch-size 110 --topk 0 --emb-dim 1024 --n_inner 40 --TeachAug 1 --alpha 0.2 -k 200 --unk 1
# python test_npmi_vic.py 20ng  27.0 --std_coeff 27.0 --cov_coeff 0.3 --o output/TA/20ng/vic/bs110_sigUNK/noGELU/K200/a02 --topk 0 -k 200
# find ./output/TA/20ng/vic/bs110_sigUNK/K200/a02 -type f -size +55M -delete

#IMDb
python run_scholar_vic_2.1.py $input2 --o output/TA_re/IMDb/vic/bs500_sigUNK/K20 --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --batch-size 500 --topk 0 --emb-dim 1024 --n_inner 40 --TeachAug 1 --unk 1 -k 20
python test_npmi_vic.py IMDb --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --o output/TA_re/IMDb/vic/bs500_sigUNK/K20 --topk 0 -k 20
find ./output/TA_re/IMDb/vic/bs500_sigUNK/K20 -type f -size +50M -delete
# python run_scholar_vic_2.1.py $input2 --o output/TA/IMDb/vic/bs300_sigUNK_re --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --batch-size 300 --topk 0 --emb-dim 1024 --n_inner 40 --TeachAug 1 --unk 1
# python test_npmi_vic.py IMDb --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --o output/TA/IMDb/vic/bs300_sigUNK_re --topk 0
# python run_scholar_vic_2.1.py $input2 --o output/TA/IMDb/vic/bs300_sigUNK/noGELU/K200/a05 --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --batch-size 300 --topk 0 --emb-dim 1024 --n_inner 40 --TeachAug 1 --unk 1 --alpha 0.5 -k 200
# python test_npmi_vic.py IMDb --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --o output/TA/IMDb/vic/bs300_sigUNK/noGELU/K200/a05 --topk 0 -k 200


#wiki
python run_scholar_vic_2.1.py $input3 --o output/TA_re/wiki/vic/bs300_sigUNK/K20 --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --batch-size 300 --topk 0 --emb-dim 1024 --n_inner 40 --TeachAug 1 -l 0.001 --alpha 0.01 -k 20
python test_npmi_vic.py wiki --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --o output/TA_re/wiki/vic/bs300_sigUNK/K20 --topk 0 -k 20
find ./output/TA_re/wiki/vic/bs300_sigUNK/K20 -type f -size +50M -delete
python run_scholar_vic_2.1.py $input3 --o output/TA_re/wiki/vic/bs300_sigUNK/K50 --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --batch-size 300 --topk 0 --emb-dim 1024 --n_inner 40 --TeachAug 1 -l 0.001 --alpha 0.01 -k 50
python test_npmi_vic.py wiki --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --o output/TA_re/wiki/vic/bs300_sigUNK/K50 --topk 0 -k 50
find ./output/TA_re/wiki/vic/bs300_sigUNK/K50 -type f -size +50M -delete
python run_scholar_vic_2.1.py $input3 --o output/TA_re/wiki/vic/bs300_sigUNK/K200/a02 --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --batch-size 300 --topk 0 --emb-dim 1024 --n_inner 40 --TeachAug 1 -l 0.001 --alpha 0.2 -k 200
python test_npmi_vic.py wiki --sim_coeff 36.0 --std_coeff 36.0 --cov_coeff 0.5 --o output/TA_re/wiki/vic/bs300_sigUNK/K200/a02 --topk 0 -k 200
find ./output/TA_re/wiki/vic/bs300_sigUNK/K200/a02 -type f -size +50M -delete