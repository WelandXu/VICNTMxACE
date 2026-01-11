#!/bin/bash
# VICNTMxACE
# python coherence_cv.py --path ../output/TA_re/IMDb/vic/bs500_sigUNK/K20 --dataset IMDb --K 20
# python coherence_cv.py --path ../output/TA_re/wiki/vic/bs300_sigUNK/K20 --dataset wiki --K 20
# python coherence_cv.py --path ../output/TA_re/wiki/vic/bs300_sigUNK/K50 --dataset wiki --K 50
python coherence_cv.py --path ../output/TA_re/wiki/vic/bs300_sigUNK/K200/a02 --dataset wiki --K 200
# python coherence_cv.py --path ../output/TA/IMDb/vic/bs300_sigUNK --dataset IMDb --K 50
# python coherence_cv.py --path ../output/TA/IMDb/vic/bs300_sigUNK/K200/a05 --dataset IMDb --K 200
# python coherence_cv.py --path ../output/TA/wiki/vic/bs300_sigUNK --dataset wiki --K 50
# python coherence_cv.py --path ../output/TA/wiki/vic/bs300_sigUNK/K200/a02 --dataset wiki --K 200
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_sigUNK/K20 --dataset 20ng --K 20
# ablation
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_sigUNK/noCNN --dataset 20ng --K 50
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_sigUNK/noemb --dataset 20ng --K 50
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_sigUNK/noTA --dataset 20ng --K 50
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_singUNK/nowd --dataset 20ng --K 50
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_sigUNK/K200/a02/noCNN --dataset 20ng --K 200
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_sigUNK/K200/a02/noemb --dataset 20ng --K 200
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_sigUNK/K200/a02/noTA --dataset 20ng --K 200
# python coherence_cv.py --path ../output/TA/20ng/vic/bs110_singUNK/K200/a02/nowd --dataset 20ng --K 200

# VICNTM
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/IMDb/vic/bs500_sigUNK/K20 --dataset IMDb --K 20 --topk 15
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/wiki/vic/bs300_sigUNK/K20 --dataset wiki --K 20 --topk 15
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/wiki/vic/bs300_sigUNK/K50 --dataset wiki --K 50 --topk 15
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/wiki/vic/bs300_sigUNK/K200/a02 --dataset wiki --K 200 --topk 15

# CLNTM
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/IMDb/CLNTM/bs500/K20 --dataset IMDb --K 20 --topk 15
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/wiki/CLNTM/bs300/K20 --dataset wiki --K 20 --topk 15
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/wiki/CLNTM/bs300/K50 --dataset wiki --K 50 --topk 15
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/wiki/CLNTM/bs300/K200/a02 --dataset wiki --K 200 --topk 15

# SCHOLAR
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/IMDb/SCHOLAR/bs500/K20 --dataset IMDb --K 20 --topk 15
# python coherence_cv.py --path ../../VICNTM-Resume/output/v5/wiki/SCHOLAR/bs300/K20 --dataset wiki --K 20 --topk 15

#ECRTM
# python coherence_cv.py --path ../../ECRTM/ECRTM/output/20NG --bs 110 --K 20
# python coherence_cv.py --path ../../ECRTM/ECRTM/output/20NG --bs 110 --K 50
# python coherence_cv.py --path ../../ECRTM/ECRTM/output/20NG --bs 110 --K 200
# python coherence_cv.py --path ../../ECRTM/ECRTM/output/IMDb --bs 300 --K 50
# python coherence_cv.py --path ../../ECRTM/ECRTM/output/IMDb --bs 300 --K 200
# python coherence_cv.py --path ../../ECRTM/ECRTM/output/wiki --bs 300 --K 50
# python coherence_cv.py --path ../../ECRTM/ECRTM/output/wiki --bs 300 --K 200
