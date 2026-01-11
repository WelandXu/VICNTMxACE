from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
import pickle
import random
from scipy import sparse
import itertools
from scipy.io import savemat, loadmat
import re
import string
import os
import json
from itertools import chain
from sklearn.datasets import fetch_20newsgroups
import pandas as pd
import matplotlib.pyplot as plt
import sys

# Maximum / minimum document frequency
max_df = 1.0
min_df = 100  # choose desired value for min_df

# Read stopwords
with open('stops.txt', 'r') as f:
    stops = f.read().split('\n')

# Read data
print('reading data...')

## for init texts for BERT augmentation and TA+Difformer training
train_data = fetch_20newsgroups(subset='train') # optional: remove=('headers', 'footers', 'quotes')
test_data = fetch_20newsgroups(subset='test')

init_docs_tr = [re.findall(r'''[\w']+|[.,!?;-~{}`´_<=>:/@*()&'$%#"]''', train_data.data[doc]) for doc in range(len(train_data.data))]
init_docs_ts = [re.findall(r'''[\w']+|[.,!?;-~{}`´_<=>:/@*()&'$%#"]''', test_data.data[doc]) for doc in range(len(test_data.data))]

def contains_punctuation(w):
    return any(char in string.punctuation for char in w)

def contains_numeric(w):
    return any(char.isdigit() for char in w)

init_docs = init_docs_tr + init_docs_ts
init_docs = [[w.lower() for w in init_docs[doc] if not contains_punctuation(w)] for doc in range(len(init_docs))]
init_docs = [[w for w in init_docs[doc] if not contains_numeric(w)] for doc in range(len(init_docs))]
init_docs = [[w for w in init_docs[doc] if len(w)>2] for doc in range(len(init_docs))] 
init_docs = [" ".join(init_docs[doc]) for doc in range(len(init_docs))]

# Create count vectorizer
print('counting document frequency of words...')
cvectorizer = CountVectorizer(min_df=min_df, max_df=max_df, stop_words=None)
cvz = cvectorizer.fit_transform(init_docs).sign()

# Get vocabulary_base
print('building the vocabulary_base...')
sum_counts = cvz.sum(axis=0)
v_size = sum_counts.shape[1]
sum_counts_np = np.zeros(v_size, dtype=int)
for v in range(v_size):
    sum_counts_np[v] = sum_counts[0,v]
word2id = dict([(w, cvectorizer.vocabulary_.get(w)) for w in cvectorizer.vocabulary_])
id2word = dict([(cvectorizer.vocabulary_.get(w), w) for w in cvectorizer.vocabulary_])
del cvectorizer
print('  initial vocabulary_base size: {}'.format(v_size))

# Sort elements in vocabulary_base
idx_sort = np.argsort(sum_counts_np)
vocab_aux = [id2word[idx_sort[cc]] for cc in range(v_size)]

# Filter out stopwords (if any)
vocab_aux = [w for w in vocab_aux if w not in stops]
print('  vocabulary size after removing stopwords from list: {}'.format(len(vocab_aux)))

# Create dictionary and inverse dictionary (base)
vocab = vocab_aux
del vocab_aux
word2id = dict([(w, j) for j, w in enumerate(vocab)])
id2word = dict([(j, w) for j, w in enumerate(vocab)])

# Split in train/test/valid 48/12/40 
print('tokenizing documents and splitting into train/test/valid...')
# num_docs_tr = round(len(init_docs) * 0.85)
trSize = round(len(init_docs) * 0.48)
tsSize = round(len(init_docs) * 0.40)
vaSize = len(init_docs) - trSize - tsSize
np.random.seed(42)
idx_permute = np.random.permutation(trSize+vaSize).astype(int)

# Remove words not in train_data
vocab = list(set([w for idx_d in range(trSize) for w in init_docs[idx_permute[idx_d]].split() if w in word2id]))
word2id = dict([(w, j) for j, w in enumerate(vocab)])
id2word = dict([(j, w) for j, w in enumerate(vocab)])
print('  vocabulary after removing words not in train: {}'.format(len(vocab)))

docs_tr = [[word2id[w] for w in init_docs[idx_permute[idx_d]].split() if w in word2id] for idx_d in range(trSize)]
docs_va = [[word2id[w] for w in init_docs[idx_permute[idx_d+trSize]].split() if w in word2id] for idx_d in range(vaSize)]
docs_ts = [[word2id[w] for w in init_docs[idx_d+trSize+vaSize].split() if w in word2id] for idx_d in range(tsSize)]

print('  number of documents (train): {} [this should be equal to {}]'.format(len(docs_tr), trSize))
print('  number of documents (test): {} [this should be equal to {}]'.format(len(docs_ts), tsSize))
print('  number of documents (valid): {} [this should be equal to {}]'.format(len(docs_va), vaSize))

path_save = './20NG_v5/'
if not os.path.isdir(path_save):
    os.system('mkdir -p ' + path_save)

# Remove empty documents
print('removing empty documents...')

def remove_empty(in_docs):
    return [doc for doc in in_docs if doc!=[]]
def remove_short(in_docs):
    return [doc for doc in in_docs if doc!=[]]

# docs_all = remove_short(docs_all)
docs_tr = remove_short(docs_tr)
docs_ts = remove_short(docs_ts)
docs_va = remove_short(docs_va)

# Remove training docs with word types < 30
docs_tr = [doc for doc in docs_tr if len(set(doc))>=30]

# Remove valid and test documents with length=1
docs_va = [doc for doc in docs_va if len(doc)>1]
docs_ts = [doc for doc in docs_ts if len(doc)>1]

print(f"number of training: {len(docs_tr)}")

texts_tr = [' '.join([id2word[id] for id in doc]) for doc in docs_tr]
texts_ts = [' '.join([id2word[id] for id in doc]) for doc in docs_ts]
texts_va = [' '.join([id2word[id] for id in doc]) for doc in docs_va]

def save_texts(texts, file_name):
    with open(f'{path_save}/{file_name}', 'w') as f:
        f.write("\n".join(texts))

save_texts(texts_tr, 'preprocessed_tr.txt')
save_texts(texts_ts, 'preprocessed_ts.txt')
save_texts(texts_va, 'preprocessed_va.txt')

print('preprocessed texts saved.')

# Getting lists of words and doc_indices
print('creating lists of words...')

def create_list_words(in_docs):
    return [x for y in in_docs for x in y]

# words_all = create_list_words(docs_all)
words_tr = create_list_words(docs_tr)
words_ts = create_list_words(docs_ts)

# words_ts_h1 = create_list_words(docs_ts_h1)
# words_ts_h2 = create_list_words(docs_ts_h2)
words_va = create_list_words(docs_va)


# print('  len(words_all): ', len(words_all))
print('  len(words_tr): ', len(words_tr))
print('  len(words_ts): ', len(words_ts))
# print('  len(words_ts_h1): ', len(words_ts_h1))
# print('  len(words_ts_h2): ', len(words_ts_h2))
print('  len(words_va): ', len(words_va))


# Get doc indices
print('getting doc indices...')

def create_doc_indices(in_docs):
    aux = [[j for i in range(len(doc))] for j, doc in enumerate(in_docs)]
    return [int(x) for y in aux for x in y]

# doc_indices_all = create_doc_indices(docs_all)
doc_indices_tr = create_doc_indices(docs_tr)
doc_indices_ts = create_doc_indices(docs_ts)
# doc_indices_ts_h1 = create_doc_indices(docs_ts_h1)
# doc_indices_ts_h2 = create_doc_indices(docs_ts_h2)
doc_indices_va = create_doc_indices(docs_va)

# print('  len(np.unique(doc_indices_all)): {} [this should be {}]'.format(len(np.unique(doc_indices_all)), len(docs_all)))
print('  len(np.unique(doc_indices_tr_base)): {} [this should be {}]'.format(len(np.unique(doc_indices_tr)), len(docs_tr)))
print('  len(np.unique(doc_indices_ts_base)): {} [this should be {}]'.format(len(np.unique(doc_indices_ts)), len(docs_ts)))
# print('  len(np.unique(doc_indices_ts_h1)): {} [this should be {}]'.format(len(np.unique(doc_indices_ts_h1)), len(docs_ts_h1)))
# print('  len(np.unique(doc_indices_ts_h2)): {} [this should be {}]'.format(len(np.unique(doc_indices_ts_h2)), len(docs_ts_h2)))
print('  len(np.unique(doc_indices_va_base)): {} [this should be {}]'.format(len(np.unique(doc_indices_va)), len(docs_va)))

# Number of documents in each set
# n_docs_all = len(docs_all)
n_docs_tr = len(docs_tr)
n_docs_ts = len(docs_ts)
# n_docs_ts_h1 = len(docs_ts_h1)
# n_docs_ts_h2 = len(docs_ts_h2)
n_docs_va = len(docs_va)

# Remove unused variables
# del docs_all
del docs_tr
del docs_ts
del docs_va
# del docs_ts_h1
# del docs_ts_h2

# Create bow representation
print('creating bow representation...')

def create_bow(doc_indices, words, n_docs, vocab_size):
    return sparse.coo_matrix(([1]*len(doc_indices),(doc_indices, words)), shape=(n_docs, vocab_size)).tocsr()

# bow_all = create_bow(doc_indices_all, words_all, n_docs_all, len(vocab))
bow_tr = create_bow(doc_indices_tr, words_tr, n_docs_tr, len(vocab))
bow_ts = create_bow(doc_indices_ts, words_ts, n_docs_ts, len(vocab))
print('   len(bow_ts): ', bow_ts.shape[0])
# bow_ts_h1 = create_bow(doc_indices_ts_h1, words_ts_h1, n_docs_ts_h1, len(vocab))
# bow_ts_h2 = create_bow(doc_indices_ts_h2, words_ts_h2, n_docs_ts_h2, len(vocab))
bow_va = create_bow(doc_indices_va, words_va, n_docs_va, len(vocab))
print('   len(bow_va): ', bow_va.shape[0])

# del words_all
del words_tr
del words_ts
# del words_ts_h1
# del words_ts_h2
del words_va
del doc_indices_tr
del doc_indices_ts
# del doc_indices_ts_h1
# del doc_indices_ts_h2
del doc_indices_va

# Write the vocabulary to a file

with open(path_save + 'vocab.pkl', 'wb') as f:
    pickle.dump(vocab, f)
with open(path_save + 'vocab.json','w') as f:
    json.dump(vocab, f)
del vocab

# Split bow intro token/value pairs
print('splitting bow intro token/value pairs and saving to disk...')

def split_bow(bow_in, n_docs):
    indices = [[w for w in bow_in[doc,:].indices] for doc in range(n_docs)]
    counts = [[c for c in bow_in[doc,:].data] for doc in range(n_docs)]
    print(len(indices),len(counts))
    return indices, counts

def _to_numpy_array(documents):
    return np.array([[np.array(doc) for doc in documents]], dtype=object).squeeze()

bow_tr_tokens, bow_tr_counts = split_bow(bow_tr, n_docs_tr)
# savemat(path_save + 'bow_tr_tokens.mat', {'tokens': bow_tr_tokens}, do_compression=True)
# savemat(path_save + 'bow_tr_counts.mat', {'counts': bow_tr_counts}, do_compression=True)
train_dataset={
    'tokens': _to_numpy_array(bow_tr_tokens),
    'counts': _to_numpy_array(bow_tr_counts)
}
del bow_tr
del bow_tr_tokens
del bow_tr_counts

bow_ts_tokens, bow_ts_counts = split_bow(bow_ts, n_docs_ts)
# savemat(path_save + 'bow_ts_tokens.mat', {'tokens': bow_ts_tokens}, do_compression=True)
# savemat(path_save + 'bow_ts_counts.mat', {'counts': bow_ts_counts}, do_compression=True)
test_dataset={
    'test':{
        'tokens': _to_numpy_array(bow_ts_tokens),
        'counts': _to_numpy_array(bow_ts_counts)
    }
}
del bow_ts
del bow_ts_tokens
del bow_ts_counts

bow_va_tokens, bow_va_counts = split_bow(bow_va, n_docs_va)

# savemat(path_save + 'bow_va_tokens.mat', {'tokens': bow_va_tokens}, do_compression=True)
# savemat(path_save + 'bow_va_counts.mat', {'counts': bow_va_counts}, do_compression=True)
val_dataset={
    'val':{
        'tokens': _to_numpy_array(bow_va_tokens),
        'counts': _to_numpy_array(bow_va_counts)
    }
}
del bow_va
del bow_va_tokens
del bow_va_counts

dataset_base={
    # 'all':corpus_dataset,
    'train':train_dataset,
    'validation':val_dataset,
    'test':test_dataset
}
with open(path_save + 'dataset_20ng.pkl', 'wb') as f:
    pickle.dump(dataset_base,f)

print('Data ready !!')
print('*************')