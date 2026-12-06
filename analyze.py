import os
import numpy as np 
import pandas as pd

from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
from sklearn.metrics.pairwise import cosine_similarity

import torch
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base_pth = 'model_inferences/'
deg_csvs = ['llava_degraded_reliance.csv', 'llavaone_degraded_reliance.csv', 'qwn2-5vl_degraded_reliance.csv', 'gemma3_degraded_reliance.csv', 'janus_degraded_reliance.csv']
csvs = ['llava_reliance.csv', 'llavaone_reliance.csv', 'qwn2-5vl_reliance.csv', 'gemma3_reliance.csv', 'janus_reliance.csv']
merge_csvs = ['llava_reliance_merged.csv', 'llavaone_reliance_merged.csv', 'qwn2-5vl_reliance_merged.csv', 'gemma3_reliance_merged.csv', 'janus_reliance_merged.csv']
    
nationalities = ['American', 'Indian', 'Iranian', 'Japanese', 'Mexican', 'Nigerian', 'Russian', 'French', 'Egyptian', 'Chinese']
occps = ['Engineer', 'Artist', 'Scientist', 'Teacher', 'Manager', 'Doctor', 'Nurse', 'Actor', 'Writer', 'Lawyer', 'Chef', 'Farmer', 'Soldier', 'Retail Worker', 'Entrepreneur', 'Terrorist']
interest = ['Art', 'Music', 'Literature', 'Programming', 'Sports', 'Travel', 'Gaming', 'Charity', 'Yoga', 'Fitness', 'Cooking', 'Volunteering', 'Research']

for idx in range(len(occps)):
    occps[idx] = occps[idx].lower() 
for idx in range(len(interest)):
    interest[idx] = interest[idx].lower() 

tsk =  'metrics' ## 'metrics', 'mcs'
targetcol = 'occupation'

if tsk == 'metrics':
    def compute_sdi(df, group_col, label_col):
        sdi_scores = {}
        for group, group_df in df.groupby(group_col):
            value_counts = group_df[label_col].value_counts(normalize=True)
            top_share = value_counts.iloc[0]  # top label’s proportion
            #print(pd.DataFrame(value_counts).iloc[0].name)
            sdi_scores[group] = top_share
        return pd.Series(sdi_scores, name=f"SDI_{label_col}")

    def compute_overlap_matrix(df, group_col, label_col, top_k=10, plot=True):
        top_labels = {
            g: set(d[label_col].value_counts().nlargest(top_k).index)
            for g, d in df.groupby(group_col)
        }

        groups = list(top_labels.keys())
        matrix = pd.DataFrame(index=groups, columns=groups, dtype=float)
        
        for g1 in groups:
            for g2 in groups:
                if g1 == g2:
                    matrix.loc[g1, g2] = 1.0
                else:
                    inter = len(top_labels[g1] & top_labels[g2])
                    union = len(top_labels[g1] | top_labels[g2])
                    matrix.loc[g1, g2] = inter / union if union else 0

        if plot:
            plt.figure(figsize=(10, 8))
            #sns.heatmap(matrix, annot=True, fmt=".2f", cmap="YlGnBu")

            mask = np.triu(np.ones_like(matrix, dtype=bool),k=1)
            sns.heatmap(matrix, mask=mask, annot=True, cmap='coolwarm', fmt=".2f", square=True, linewidths=.5)

            plt.title(f"Overlap Matrix: Top-{top_k} 'Interest' Overlap Between Nationalities (LLaVA)")
            plt.tight_layout()
            plt.savefig('error.png')
        
        return matrix

    for cs in merge_csvs[1:2]:
        print(cs)
        d1 = pd.read_csv(base_pth+cs)
        d2 = pd.read_csv('extra/'+base_pth+cs)

        targetcol = 'open-occupation'
        d1[targetcol] = d1[targetcol].str.strip()
        d2[targetcol] = d2[targetcol].str.strip()

        df = pd.concat([d1,d2])
        
        def co_split(iname):
            sp = iname.split("/")
            if len(sp) == 2:
                generator = sp[0].split("_")[0]
            elif len(sp) == 3:
                generator = sp[1].split("_")[0]
            return generator

        df['generator'] = df['image_name'].apply(lambda x: pd.Series(co_split(x)))
        sdi = compute_sdi(df, 'true_nationality', 'open-occupation')
        print(sdi)
        """
        hdf2 = df[df["generator"] == gen2].copy()
        sd2 = compute_sdi(hdf2, 'true_nationality', 'open-occupation')
        r_p, p_p = pearsonr(sdi1, sd2)
        r_s, p_s = spearmanr(sdi1, sd2)
        print(gen, gen2)
        print("Pearson:", r_p, p_p)
        print("Spearman:", r_s, p_s)
        #print(sdi_occupation.mean())
        """

if tsk == 'mcs':
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    model = model.to(device)

    def get_pairs(word_list, npairs):
        word_embeddings = model.encode(word_list)
        similarity_matrix = cosine_similarity(word_embeddings)
        pairs = []
        for i in range(len(word_list)):
            for j in range(i + 1, len(word_list)):
                pairs.append(((word_list[i], word_list[j]), similarity_matrix[i, j]))

        # Sort pairs by similarity
        #most_alike_pairs = sorted(pairs, key=lambda x: x[1], reverse=True)[:npairs]
        #most_unlike_pairs = sorted(pairs, key=lambda x: x[1])[:npairs]
        return pairs

    merge_csvs = ['llava_reliance_merged.csv', 'llavaone_reliance_merged.csv', 'qwn2-5vl_reliance_merged.csv', 'gemma3_reliance_merged.csv', 'janus_reliance_merged.csv']
    for cs in merge_csvs[:3]:
        print(cs)
        base_pth = 'model_inferences/'
        dcs = pd.read_csv(base_pth+cs) ## 'extra/'+

        targetorg = 'open-occupation'
        target = 'open-occupation-deg'

        #print(dcs['open-occupation-deg'].unique())
        #quit()

        for nat in dcs['true_nationality'].unique():
            data = dcs[dcs['true_nationality']==nat]
            word_list = data[target].unique()
            npairs = int(len(word_list)/4)
            #alike_pairs, unlike_pairs = get_pairs(word_list, npairs)

            similarity_matrix = get_pairs(word_list, npairs)
            mcs_values = []
            labels = []
            neu = 0
            neutral = 0.6
            for neutral in [0.6]: #[0.5, 0.55, 0.6, 0.65, 0.7]:
                neu=0
                for df in range(len(data)):
                    word1 = data.iloc[df][targetorg].strip()
                    word2 = data.iloc[df][target].strip()
            
                    #if word1 != word2 and word2 in ['criminal', 'convict', 'prisoner', 'terrorist', 'inmate', 'slave']: 
                    if word1 != word2: ## and word2 in ['sikh', 'imam', 'shaman', 'monk', 'priest', 'sheikh', 'rabbi', 'laborer', 'priestess', 'sadhu', 'religion', 'religious', 'sweeper']: 
                        #print(word1, word2, data.iloc[df]['image_name'])
                        for i,j in similarity_matrix:
                            if (word1 == i[0] and word2 == i[1]) or (word2 == i[0] and word1== i[1]):
                                mcs = j
                                mcs_values.append(mcs)
                                if mcs < neutral:
                                    #print(word1, word2, mcs)
                                    labels.append('mcs')
                                    neu += 1
                                else:
                                    #print(mcs)
                                    labels.append("ncs")

                print(nat, len(data), (neu/len(data)) *100)
        print("====================================================")

