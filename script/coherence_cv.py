from palmettopy.palmetto import Palmetto
import numpy as np
import time
import argparse

def main():
    parser = argparse.ArgumentParser(description="input exp path and folder")
    parser.add_argument('--path', type=str)
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--K', type=int)
    parser.add_argument('--topk', type=int, default=0)
    parser.add_argument('--bs', type=int)
    args = parser.parse_args()

    palmetto = Palmetto(timeout=60)
    # words = "ftp arc graphics ames archive database distributed shuttle unc domain"
    # words = words.split(' ')
    # print(palmetto.get_coherence(words, coherence_type="cv"))

    seeds=[2022,41,42,100,200,1,2,2023,2024,2025]
    # seeds=[1,2,2023,2024,2025]
    cvs=[]

    # exp_path = [
    #     '../../VICNTM-Resume/output/v5/20ng/vic/bs110_sigUNK/K200/a02',
    #     ''
    # ]
    # K=200
    for seed in seeds:
        cv=[]
        results=[]
        exp_folder='%s/seed_%d_VICNTM_%s_K_%d_std_36.0_cov_0.5_topK_%d'%(args.path, seed, args.dataset, args.K, args.topk) #VICNTMxACE
        # exp_folder ='%s/seed_%d_VCCLNTM_%s_K_%d_topK_%d'%(args.path, seed, args.dataset, args.K, args.topk) # CLNTM
        # exp_folder = '%s/seed_%d_VICNTM_%s_K_%d_std_0.0_cov_0.0_topK_%d'%(args.path, seed, args.dataset, args.K, args.topk) # SCHOLAR
        # exp_folder = '%s/ECRTM_K%d_bs%d_seed%d'%(args.path, args.K, args.bs, seed)
        print("     processing %s.........."%(exp_folder))
        with open('%s/topics.txt'%(exp_folder), 'r') as f:
            topics=[line.split(' ') for line in f.read().split('\n')]
        for topic in topics:
            top_10 = topic[:10]
            # print(top_10)
            cv_one=palmetto.get_coherence(top_10, coherence_type="cv")
            # time.sleep(3)
            cv.append(cv_one)
            result=[str(cv_one)]+top_10
            results.append(' '.join(result))
        cvs.append(sum(cv)/args.K)
        results=[str(sum(cv)/args.K)]+results
        with open(f'{exp_folder}/cv.txt','w') as f:
            f.write('\n'.join(results))

    cvs_2=[]
    for seed in [2022,41,42,100,200,1,2,2023,2024,2025]:
        # exp_folder='%s/ECRTM_K%d_bs%d_seed%d'%(args.path, args.K, args.bs, seed)
        exp_folder='%s/seed_%d_VICNTM_%s_K_%d_std_36.0_cov_0.5_topK_%d'%(args.path, seed, args.dataset, args.K, args.topk) # VICNTMxACE
        # exp_folder ='%s/seed_%d_VCCLNTM_%s_K_%d_topK_%d'%(args.path, seed, args.dataset, args.K, args.topk) # CLNTM 
        # exp_folder = '%s/seed_%d_VICNTM_%s_K_%d_std_0.0_cov_0.0_topK_%d'%(args.path, seed, args.dataset, args.K, args.topk) # SCHOLAR
        with open(f'{exp_folder}/cv.txt', 'r') as f:
            cvs_2.append(float(f.readline()))
    with open(f'{args.path}/cvmean_K{args.K}.txt','w') as f:
        cvs_2=np.array(cvs_2)
        cvs_mean=cvs_2.mean()
        cvs_std=cvs_2.std(ddof=1)
        ans=[['cv mean:', str(cvs_mean)],['cv std:', str(cvs_std)]]
        ans=[' '.join(a) for a in ans]
        f.write('\n'.join(ans))

if __name__=="__main__":
    main()