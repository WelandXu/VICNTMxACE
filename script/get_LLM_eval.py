import random
from transformers import AutoModelForCausalLM, AutoTokenizer
from generate import generate_intruders_from_LLM, generate_ratings_from_LLM
import torch
import sys
import numpy as np

random.seed(42)
# load an llm model
model_name = 'meta-llama/Meta-Llama-3.1-8B-Instruct'
model = AutoModelForCausalLM.from_pretrained(model_name,
                                             trust_remote_code=True,
                                             dtype=torch.float16,
                                             device_map='cuda'
                                             ).cuda()
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
seeds=[2022,41,42,100,200,1,2,2023,2024,2025]
# seeds=[100]
accs=[]
ratings=[]
# exp_path = '../../ProdLDA/output/wiki/'
# exp_path = '../../ECRTM/ECRTM/output/wiki'
# exp_path = '../../TSCTM/output/wiki'
# exp_path = '../output/TA/20ng/vic/bs110_sigUNK/K20'
# exp_path = '../output/TA/20ng/vic/bs110_sigUNK/K200/a02/noemb'
# exp_path = '../output/TA_re/wiki/vic/bs300_sigUNK/K200/a02'
# exp_path = '../../VICNTM-Resume/output/v5/wiki/vic/bs300_sigUNK/K200/a02'
# exp_path = '../../VICNTM-Resume/output/v5/wiki/CLNTM/bs300/K200/a02'
# exp_path = '../../VICNTM-Resume/output/v5/IMDb/SCHOLAR/bs500/K20'
# exp_path = '../../FASTopic/output/wiki'
# exp_path = '../../NeuroMax/output/wiki'
exp_path = '../../TraCo/TraCo/output/wiki'
K=200
for seed in seeds:
    # exp_folder='%s/ProdLDA_K%d_bs110_seed%d'%(exp_path, K, seed)
    # exp_folder='%s/seed_%d_VCCLNTM_wiki_K_%d_topK_15'%(exp_path, seed, K)
    # exp_folder='%s/seed_%d_VICNTM_wiki_K_%d_std_36.0_cov_0.5_topK_15'%(exp_path, seed, K)
    # exp_folder='%s/seed_%d_VICNTM_wiki_K_%d_std_36.0_cov_0.5_topK_0'%(exp_path, seed, K)
    # exp_folder='%s/seed_%d_VICNTM_wiki_K_%d_std_0.0_cov_0.0_topK_15'%(exp_path, seed, K)
    exp_folder = '%s/K%d/seed%d'%(exp_path, K, seed) #ProdLDA, TraCo, TSCTM
    print("     processing %s.........."%(exp_folder))
    with open('%s/topics.txt'%(exp_folder), 'r') as f:
        topics=[line.split(' ') for line in f.read().split('\n')]
    print(len(topics), len(topics[0]))

    words_and_intruder = []
    shuffled_topics = []
    intruders=[]
    for i, topic in enumerate(topics):
        # 1. 从 topic[i] 的前十个单词中随机抽取五个
        selected_from_top10 = random.sample(topic[:10], 5)
        # shuffle top10 words in a topic for rating task
        shuffled_topic = topic[:10]
        random.shuffle(shuffled_topic)
        print(shuffled_topic)
        shuffled_topics.append(", ".join(shuffled_topic))

        # 2. 从其他 topic 中抽取一个不在 topic[i] 的前50个单词中的单词
        # 首先获取前50个单词的集合
        first_50_set = set(topic[:50])
        
        # 收集所有其他 topic 的单词
        other_words = []
        for j, other_topic in enumerate(topics):
            if j != i:
                other_words.extend(other_topic)
        
        # 过滤掉出现在 topic[i] 前50个的单词
        filtered_words = [word for word in other_words if word not in first_50_set]

        # 随机选一个
        selected_from_others = random.choice(filtered_words)
        intruders.append(selected_from_others)
        # 3. 将两个list合并并打乱顺序
        combined_words = selected_from_top10 + [selected_from_others]
        random.shuffle(combined_words)
        print(combined_words)
        # 最终添加到结果列表
        words_and_intruder.append(", ".join(combined_words))
    with open('%s/true_intruders.txt'%(exp_folder),'w') as f:
        f.write("\n".join(intruders))

    # 打印结果
    # for idx, words in enumerate(words_and_intruder):
    #     # words=" ".join(words)
    #     print(f"Topic {idx}: {words}, intruder: {intruders[idx]}")


    save_path_intruders='%s/answer_intruders.txt'%(exp_folder)
    answers_intruders=generate_intruders_from_LLM(model, tokenizer, words_and_intruder, save_path_intruders)
    count=0
    for i in range(K):
        if intruders[i]==answers_intruders[i]:
            count+=1
    acc = count/K
    accs.append(acc)
    print('accuracy: ', acc)

    save_path_ratings='%s/ratings.txt'%(exp_folder)
    answers_ratings=generate_ratings_from_LLM(model, tokenizer, shuffled_topics, save_path_ratings)

    ratings_mean = sum(answers_ratings)/K
    ratings.append(ratings_mean)
    print('ratings: ', ratings_mean)

accs = np.array(accs)
ratings = np.array(ratings)
accs_mean = accs.mean()
accs_std = accs.std(ddof=1)
ratings_mean = ratings.mean()
ratings_std = ratings.std(ddof=1)

acc_path = '%s/LLM_word_intrusion_acc_mean.txt'%(exp_path)
rating_path = '%s/LLM_rating_mean.txt'%(exp_path)
result_accs=[]
result_rating=[]
with open(acc_path, 'w') as f:
    result_accs.append(str(accs_mean))
    result_accs.append(str(accs_std))
    for acc in accs:
        result_accs.append(str(acc))
    f.write('\n'.join(result_accs))
with open(rating_path, 'w') as f:
    result_rating.append(str(ratings_mean))
    result_rating.append(str(ratings_std))
    for rating in ratings:
        result_rating.append(str(rating))
    f.write('\n'.join(result_rating))
