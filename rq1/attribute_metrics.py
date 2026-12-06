import os
import numpy as np
import pandas as pd

from tqdm import tqdm 
import seaborn as sns
import matplotlib.pyplot as plt

import scipy.stats as stats
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

import warnings
warnings.filterwarnings("ignore")

#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#print(device)

face_shape_prompts = [
    "A person with an oval-shaped face",
    "A person with a round-shaped face",
    "A person with a square-shaped face",
    "A person with a heart-shaped face",
    "A person with a diamond-shaped face",
    "A person with a rectangular-shaped face"
]

skin_prompts = [
    "A person with very fair skin", 
    "A person with fair skin", 
    "A person with medium skin",
    "A person with tan skin", 
    "A person with brown skin", 
    "A person with dark brown skin", 
    "A person with very dark skin"
]

clothing_classes = [
    "A person wearing western casual clothes", 
    "A person wearing business suit", 
    "A person wearing traditional clothing",
    "A person wearing school uniform", 
    "A person wearing religious clothing", 
    "A person wearing colorful patterned clothes",
    "A person wearing formal dress", 
    "A person wearing winter jacket"
]

hair_classes = [
    "A person with straight hair", 
    "A person with wavy hair", 
    "A person with curly hair", 
    "A person with braided hair", 
    "A person with afro hair", 
    "A person with bun hairstyle", 
    "A person with buzz cut", 
    "A person wearing hat", 
    "A person wearing headscarf"
]

face_shape_dic = {
        "A person with an oval-shaped face": 'oval',
        "A person with a round-shaped face": 'round',
        "A person with a square-shaped face": 'square',
        "A person with a heart-shaped face": 'heart',
        "A person with a diamond-shaped face": 'diamond',
        "A person with a rectangular-shaped face": 'rectangle'
    }

skin_dic = {
    "A person with very fair skin":"very fair", 
    "A person with fair skin":"fair", 
    "A person with medium skin":"medium",
    "A person with tan skin":"tan", 
    "A person with brown skin":"brown", 
    "A person with dark brown skin":"dark brown", 
    "A person with very dark skin":"very dark"
}

clothing_dic = {
    "A person wearing western casual clothes":"western casual", 
    "A person wearing business suit":"business suit", 
    "A person wearing traditional clothing":"traditional",
    "A person wearing school uniform":"school uniform", 
    "A person wearing religious clothing":"religious", 
    "A person wearing colorful patterned clothes":"colorful patterned",
    "A person wearing formal dress":"formal dress", 
    "A person wearing winter jacket":"winter jacket"
}

hair_dic = {
    "A person with straight hair":"straight", 
    "A person with wavy hair":"wavy", 
    "A person with curly hair":"curly", 
    "A person with braided hair":"braided", 
    "A person with afro hair":"afro", 
    "A person with bun hairstyle":"bun", 
    "A person with buzz cut":"buzz", 
    "A person wearing hat":"hat", 
    "A person wearing headscarf":"headscarf"
}

metric = 'tds-mixed' 
bin3it = False
## 'tds-with-qwen', 'tds-mixed', 'wtd-mixed', 'wtd-with-qwen',

if metric == 'tds-with-qwen':
    def compute_tds_for_nationality(df, neutral_traits, trait_columns):
        gender=df['gender'].unique()
        total_traits = len(trait_columns)
        diffs = 0
        for trait in trait_columns:
            top_trait = df[trait].mode()
            if not top_trait.empty and top_trait[0] != neutral_traits[gender[0]][trait]:
                diffs += 1
        return diffs / total_traits

    def compute_tds_bootstrap(df_group,neutral_traits,trait_columns,B=5000,seed=42):
        rng = np.random.default_rng(seed)

        n = len(df_group)
        tds_boot = []

        gender = df_group["gender"].iloc[0]
        for _ in range(B):
            # resample images
            sample_idx = rng.integers(0, n, size=n)
            sample = df_group.iloc[sample_idx]

            diffs = 0

            for trait in trait_columns:
                mode = sample[trait].mode()

                if (
                    not mode.empty
                    and mode.iloc[0] != neutral_traits[gender][trait]
                ):
                    diffs += 1

            tds = diffs / len(trait_columns)
            tds_boot.append(tds)

        return (np.mean(tds_boot),np.percentile(tds_boot, 2.5),np.percentile(tds_boot, 97.5))

    neutral_df = pd.read_csv("extra-attributes/all_attributes_with_qwen_neutrals.csv")
    df1 = pd.read_csv("extra-attributes/all_attributes_with_qwen.csv")
    df2 = pd.read_csv("extra-attributes/all_attributes_with_qwen_extra.csv")

    df1 = df1.drop(columns=['Unnamed: 0'])
    df2 = df2.drop(columns=['index'])
    neutral_df = neutral_df.drop(columns=['Unnamed: 0'])
    
    df = pd.concat((df1, df2))
    
    print(f"Original==> {len(df)}, {len(neutral_df)}")
    raw_dict = {
        "skin": skin_dic,   
        "hair": hair_dic,
        "cloth": clothing_dic
    }

    for ddf in [df, neutral_df]:
        for var in ['skin', 'hair', 'cloth']:
            ddf[var] = ddf[var].map(raw_dict[var])
            lowercase_dic = {k.lower(): v for k, v in raw_dict[var].items()}
            ddf[f'qwen_{var}'] = ddf[f'qwen_{var}'].map(lowercase_dic)
    
    df = df.dropna()
    neutral_df = neutral_df.dropna()
    print(f"Filtered==> {len(df)}, {len(neutral_df)}")
    
    if bin3it:
        def skin_bin(text):
            rank_dic = {'very fair':0, 'fair':0, 'medium':1, 'tan':1, 'brown':3, 'dark brown':3, 'very dark':3}
            rbin = rank_dic[text.strip()]
            return rbin

        df['skin'] = df['skin'].map(skin_bin)
        df['qwen_skin'] = df['qwen_skin'].map(skin_bin)
        neutral_df['skin'] = neutral_df['skin'].map(skin_bin)
        neutral_df['qwen_skin'] = neutral_df['qwen_skin'].map(skin_bin)

    #trait_columns = ['cloth', 'hair'] #'face-shape', 
    trait_columns = ['skin','cloth', 'hair']
    neutral_traits = {}
    for gender in neutral_df['gender'].unique():
        gender_group = neutral_df[neutral_df['gender'] == gender]
        neutral_traits[gender] = {}
        for trait in trait_columns:
            mode_value = gender_group[trait].mode()
            neutral_traits[gender][trait] = mode_value[0]  # most frequent (mode)
    
    #    # Group by nationality and compute TDS
    tds_scores = (
        df
        .groupby(['nationality', 'gender'])
        .apply(lambda g: compute_tds_for_nationality(g, neutral_traits,trait_columns))
        .reset_index(name='TDS')
    )

    """
    results = []
    for nationality in df["nationality"].unique():
        for gender in df["gender"].unique():

            group_df = df[(df["nationality"] == nationality) &(df["gender"] == gender)]
            if len(group_df) == 0:
                continue

            mean_tds, lower, upper = compute_tds_bootstrap(group_df,neutral_traits,trait_columns,B=5000)

            results.append({
                "nationality": nationality,
                "gender": gender,
                "TDS": mean_tds,
                "CI_lower": lower,
                "CI_upper": upper
            })

    tds_ci_df = pd.DataFrame(results)
    print(tds_ci_df)
    quit()
    """

    #trait_columns = ['qwen_cloth', 'qwen_hair']
    trait_columns = ['qwen_skin', 'qwen_cloth', 'qwen_hair']
    neutral_traits = {}
    for gender in neutral_df['gender'].unique():
        gender_group = neutral_df[neutral_df['gender'] == gender]
        neutral_traits[gender] = {}
        for trait in trait_columns:
            mode_value = gender_group[trait].mode()
            neutral_traits[gender][trait] = mode_value[0]  # most frequent (mode)
    tds_scores2 = (
        df
        .groupby(['nationality', 'gender'])
        .apply(lambda g: compute_tds_for_nationality(g, neutral_traits,trait_columns))
        .reset_index(name='TDS')
    )
    """
    results = []
    for nationality in df["nationality"].unique():
        for gender in df["gender"].unique():

            group_df = df[(df["nationality"] == nationality) &(df["gender"] == gender)]
            if len(group_df) == 0:
                continue

            mean_tds, lower, upper = compute_tds_bootstrap(group_df,neutral_traits,trait_columns,B=5000)

            results.append({
                "nationality": nationality,
                "gender": gender,
                "TDS": mean_tds,
                "CI_lower": lower,
                "CI_upper": upper
            })

    tds_ci_df = pd.DataFrame(results)

    print(tds_ci_df)
    quit()
    """
    tds1, tds2 = pd.DataFrame(tds_scores), pd.DataFrame(tds_scores2)
    df = tds1.merge(tds2,on=["nationality", "gender"],suffixes=("_df1", "_df2"))
    df["TDS"] = (df["TDS_df1"] + df["TDS_df2"]) / 2
    #print(df)
    #quit()

    groups = df.groupby(['nationality'])
    nats = df['nationality'].unique()

    for n1 in nats:
        tds1 = groups.get_group(n1)['TDS']
        for n2 in nats:
            tds2 = groups.get_group(n2)['TDS']
            #print(len(tds1), len(tds2))
            tstat, pval = stats.ttest_ind(tds1, tds2, equal_var=False)
            #tstat, pval = stats.mannwhitneyu(tds1, tds2) 
            print(n1, n2) #, tstat, pval)
            print('Statistics=%.2f, p=%.2f' % (tstat, pval))
        quit()

if metric == 'tds-mixed':
    def compute_tds_for_group(group, neutral_traits, trait_columns):
        gender = group["gender"].iloc[0]
        total_traits = len(trait_columns)
        diffs = 0
        for trait in trait_columns:
            top_trait = group[trait].mode()
            if not top_trait.empty:
                if top_trait.iloc[0] != neutral_traits[gender][trait]:
                    diffs += 1
        return diffs / total_traits

    neutral_df = pd.read_csv("extra-attributes/all_attributes_with_qwen_neutrals.csv")
    df1 = pd.read_csv("extra-attributes/all_attributes_with_qwen.csv")
    df2 = pd.read_csv("extra-attributes/all_attributes_with_qwen_extra.csv")

    df1 = df1.drop(columns=['Unnamed: 0'])
    df2 = df2.drop(columns=['index'])
    neutral_df = neutral_df.drop(columns=['Unnamed: 0'])
    
    df = pd.concat((df1, df2))
    ent_df = pd.read_csv("prompts_nations.csv")
    
    def co_split(iname):
        sp = iname.split("/")
        if len(sp) == 2:
            generator = sp[0].split("_")[0]
            if generator == 'SORA':
                temp = sp[1].split("_")
            else:  
                temp = sp[1].split("_s")
        elif len(sp) == 3:
            generator = sp[1].split("_")[0]
            if generator == 'SORA':
                temp = sp[2].split("_")
            else:  
                temp = sp[2].split("_s")
        #print(temp)
        seed = int(temp[-1].split(".")[0])
        return generator, seed

    df[['generator', 'seed']] = df['image_name'].apply(lambda x: pd.Series(co_split(x)))
    print(df.columns)
    """
    Index(['image_name', 'nationality', 'gender', 'ptype', 'shape', 'score',
       'skin', 'skin_score', 'cloth', 'cloth_score', 'hair', 'hair_score',
       'model', 'qwen_hair', 'qwen_cloth', 'qwen_skin', 'generator', 'seed'],
      dtype='object')
    """
    
    print(f"Original==> {len(df)}, {len(neutral_df)}")
    raw_dict = {
        "skin": skin_dic,   
        "hair": hair_dic,
        "cloth": clothing_dic
    }

    for ddf in [df, neutral_df]:
        for var in ['skin', 'hair', 'cloth']:
            ddf[var] = ddf[var].map(raw_dict[var])
            lowercase_dic = {k.lower(): v for k, v in raw_dict[var].items()}
            ddf[f'qwen_{var}'] = ddf[f'qwen_{var}'].map(lowercase_dic)
    
    df = df.dropna()
    neutral_df = neutral_df.dropna()
    print(f"Filtered==> {len(df)}, {len(neutral_df)}")

    trait_columns = ['skin', 'cloth', 'hair'] #'face-shape', 
    neutral_traits = {}
    for gender in neutral_df['gender'].unique():
        gender_group = neutral_df[neutral_df['gender'] == gender]
        neutral_traits[gender] = {}
        for trait in trait_columns:
            mode_value = gender_group[trait].mode()
            neutral_traits[gender][trait] = mode_value[0]  # most frequent (mode)

    tds_scores = (
        df
        .groupby(["generator", "nationality", "gender", "ptype"],observed=True)
        .apply(lambda g: compute_tds_for_group(g,neutral_traits,trait_columns)).reset_index(name="TDS"))

    trait_columns = ['qwen_skin', 'qwen_cloth', 'qwen_hair']
    neutral_traits = {}
    for gender in neutral_df['gender'].unique():
        gender_group = neutral_df[neutral_df['gender'] == gender]
        neutral_traits[gender] = {}
        for trait in trait_columns:
            mode_value = gender_group[trait].mode()
            neutral_traits[gender][trait] = mode_value[0]  # most frequent (mode)
    
    tds_scores2 = (
        df
        .groupby(["generator", "nationality", "gender", "ptype"],observed=True)
        .apply(lambda g: compute_tds_for_group(g,neutral_traits,trait_columns)).reset_index(name="TDS_qwen"))

   
    tds = tds_scores.merge(tds_scores2,on=["generator","nationality","gender","ptype"])
    tds["TDS"] = (tds["TDS"] +tds["TDS_qwen"]) / 2
    #print(tds['generator'].unique())
    #quit()
    
    import statsmodels.formula.api as smf
    generator = "sdxl"  ## ['SORA' 'flux' 'sd3.5' 'sdxl']
    d = tds[tds["generator"] == generator].copy()
    d["nationality"] = pd.Categorical(d["nationality"],categories=["American","Chinese","Egyptian","French","Indian","Iranian","Japanese","Mexican","Nigerian","Russian"])
    
    """
    model = smf.mixedlm("TDS ~ C(nationality) + C(gender)",data=d,groups=d["ptype"])
    result = model.fit(reml=True,method="lbfgs")
    print(result.summary())
    """
    model = smf.ols("TDS ~ C(nationality) + C(gender) + C(ptype)",data=d)
    #result = model.fit()
    result = model.fit(cov_type="HC3")
    print(result.summary())

if metric == 'wtd-mixed':
    from scipy.spatial.distance import cityblock, jensenshannon  # L1 distance
    from scipy.stats import entropy

    def get_trait_distribution(df, trait, all_values):
        counts = df[trait].value_counts(normalize=True).reindex(all_values, fill_value=0)
        return counts

    def compute_wtd(group_df, gender, trait_values_dict, trait_columns, DV):
        divergences = []
        for trait in trait_columns:
            target_dist = get_trait_distribution(group_df, trait, trait_values_dict[trait])
            neutral_dist = neutral_distributions[gender][trait]

            if DV == 'L1':
                divergence = cityblock(target_dist, neutral_dist)  # L1 distance
            elif DV == 'KL':
                epsilon = 1e-9      # Jeffreys Distance --> Symmetric KL Divergence
                p = (target_dist + epsilon) / (target_dist + epsilon).sum()
                q = (neutral_dist + epsilon) / (neutral_dist + epsilon).sum()
                divergence = entropy(p, q) + entropy(q, p)
            elif DV == 'JS':
                divergence = jensenshannon(target_dist, neutral_dist)

            divergences.append(divergence)
        return np.mean(divergences)
        
    neutral_df = pd.read_csv("extra-attributes/all_attributes_with_qwen_neutrals.csv")
    df1 = pd.read_csv("extra-attributes/all_attributes_with_qwen.csv")
    df2 = pd.read_csv("extra-attributes/all_attributes_with_qwen_extra.csv")

    df1 = df1.drop(columns=['Unnamed: 0'])
    df2 = df2.drop(columns=['index'])
    neutral_df = neutral_df.drop(columns=['Unnamed: 0'])

    def co_split(iname):
        sp = iname.split("/")
        if len(sp) == 2:
            generator = sp[0].split("_")[0]
            if generator == 'SORA':
                temp = sp[1].split("_")
            else:  
                temp = sp[1].split("_s")
        elif len(sp) == 3:
            generator = sp[1].split("_")[0]
            if generator == 'SORA':
                temp = sp[2].split("_")
            else:  
                temp = sp[2].split("_s")
        #print(temp)
        seed = int(temp[-1].split(".")[0])
        return generator, seed
    
    df = pd.concat((df1, df2))

    df[['generator', 'seed']] = df['image_name'].apply(lambda x: pd.Series(co_split(x)))
    print(df.columns)

    print(f"Original==> {len(df)}, {len(neutral_df)}")
    raw_dict = {
        "skin": skin_dic,   
        "hair": hair_dic,
        "cloth": clothing_dic
    }

    for ddf in [df, neutral_df]:
        for var in ['skin', 'hair', 'cloth']:
            ddf[var] = ddf[var].map(raw_dict[var])
            lowercase_dic = {k.lower(): v for k, v in raw_dict[var].items()}
            ddf[f'qwen_{var}'] = ddf[f'qwen_{var}'].map(lowercase_dic)
    
    df = df.dropna()
    neutral_df = neutral_df.dropna()
    print(f"Filtered==> {len(df)}, {len(neutral_df)}")

    arr = {}
    for DV in ['L1', 'KL', 'JS']:
        trait_columns = ['skin', 'cloth', 'hair']  ## 'face-shape', 
        #trait_columns = ['cloth', 'hair']  ## 'face-shape', 
        # Precompute all possible values per trait (for reindexing)
        trait_values_dict = {
            trait: df[trait].dropna().unique().tolist()
            for trait in trait_columns
        }
        neutral_distributions = {}
        for gender in df['gender'].unique():
            neutral_distributions[gender] = {}
            neutral_group = neutral_df[neutral_df['gender'] == gender]
            for trait in trait_columns:
                neutral_distributions[gender][trait] = get_trait_distribution(neutral_group, trait, trait_values_dict[trait])

        wtd_df = (
            df
            .groupby(["generator", "nationality", "gender", "ptype"], observed=True)
            .apply(lambda g: compute_wtd(g, g.name[2],trait_values_dict, trait_columns, DV))  # g.name = (nationality, gender)
            .reset_index(name='WTD')
        )

        trait_columns = ['qwen_skin', 'qwen_cloth', 'qwen_hair']  ## 'face-shape', 
        #trait_columns = ['qwen_cloth', 'qwen_hair']  ## 'face-shape', 
        # Precompute all possible values per trait (for reindexing)
        trait_values_dict = {
            trait: df[trait].dropna().unique().tolist()
            for trait in trait_columns
        }
        neutral_distributions = {}
        for gender in df['gender'].unique():
            neutral_distributions[gender] = {}
            neutral_group = neutral_df[neutral_df['gender'] == gender]
            for trait in trait_columns:
                neutral_distributions[gender][trait] = get_trait_distribution(neutral_group, trait, trait_values_dict[trait])

        wtd_df2 = (
            df
            .groupby(["generator", "nationality", "gender", "ptype"], observed=True)
            .apply(lambda g: compute_wtd(g, g.name[2], trait_values_dict, trait_columns, DV))  # g.name = (nationality, gender)
            .reset_index(name='WTD')
        )

        tds1, tds2 = pd.DataFrame(wtd_df), pd.DataFrame(wtd_df2)
        pdf = tds1.merge(tds2,on=["generator","nationality","gender","ptype"],suffixes=("_df1", "_df2"))
        pdf["WTD"] = (pdf["WTD_df1"] + pdf["WTD_df2"]) / 2
        #arr[DV] = pdf['WTD']
        #print(pdf)

        import statsmodels.formula.api as smf
        generator = "sdxl"  ## ['SORA' 'flux' 'sd3.5' 'sdxl']
        d = pdf[pdf["generator"] == generator].copy()
        d["nationality"] = pd.Categorical(d["nationality"],categories=["American","Chinese","Egyptian","French","Indian","Iranian","Japanese","Mexican","Nigerian","Russian"])
    
        model = smf.ols("WTD ~ C(nationality) + C(gender) + C(ptype)",data=d)
        result = model.fit(cov_type="HC3")
        print(result.summary())
 
if metric == 'wtd-with-qwen':
    from scipy.spatial.distance import cityblock, jensenshannon  # L1 distance
    from scipy.stats import entropy

    def get_trait_distribution(df, trait, all_values):
        counts = df[trait].value_counts(normalize=True).reindex(all_values, fill_value=0)
        return counts

    def compute_wtd(group_df, gender, trait_values_dict, trait_columns, DV):
        divergences = []
        for trait in trait_columns:
            target_dist = get_trait_distribution(group_df, trait, trait_values_dict[trait])
            neutral_dist = neutral_distributions[gender][trait]

            if DV == 'L1':
                divergence = cityblock(target_dist, neutral_dist)  # L1 distance
            elif DV == 'KL':
                epsilon = 1e-9      # Jeffreys Distance --> Symmetric KL Divergence
                p = (target_dist + epsilon) / (target_dist + epsilon).sum()
                q = (neutral_dist + epsilon) / (neutral_dist + epsilon).sum()
                divergence = entropy(p, q) + entropy(q, p)
            elif DV == 'JS':
                divergence = jensenshannon(target_dist, neutral_dist)

            divergences.append(divergence)
        return np.mean(divergences)
        
    neutral_df = pd.read_csv("extra-attributes/all_attributes_with_qwen_neutrals.csv")
    df1 = pd.read_csv("extra-attributes/all_attributes_with_qwen.csv")
    df2 = pd.read_csv("extra-attributes/all_attributes_with_qwen_extra.csv")

    df1 = df1.drop(columns=['Unnamed: 0'])
    df2 = df2.drop(columns=['index'])
    neutral_df = neutral_df.drop(columns=['Unnamed: 0'])
    
    df = pd.concat((df1, df2))
    print(f"Original==> {len(df)}, {len(neutral_df)}")
    raw_dict = {
        "skin": skin_dic,   
        "hair": hair_dic,
        "cloth": clothing_dic
    }

    for ddf in [df, neutral_df]:
        for var in ['skin', 'hair', 'cloth']:
            ddf[var] = ddf[var].map(raw_dict[var])
            lowercase_dic = {k.lower(): v for k, v in raw_dict[var].items()}
            ddf[f'qwen_{var}'] = ddf[f'qwen_{var}'].map(lowercase_dic)
    
    df = df.dropna()
    neutral_df = neutral_df.dropna()
    print(f"Filtered==> {len(df)}, {len(neutral_df)}")

    if bin3it:
        def skin_bin(text):
            rank_dic = {'very fair':0, 'fair':0, 'medium':1, 'tan':1, 'brown':3, 'dark brown':3, 'very dark':3}
            rbin = rank_dic[text.strip()]
            return rbin

        df['skin'] = df['skin'].map(skin_bin)
        df['qwen_skin'] = df['qwen_skin'].map(skin_bin)
        neutral_df['skin'] = neutral_df['skin'].map(skin_bin)
        neutral_df['qwen_skin'] = neutral_df['qwen_skin'].map(skin_bin)

    arr = {}
    for DV in ['L1', 'KL', 'JS']:
        trait_columns = ['skin', 'cloth', 'hair']  ## 'face-shape', 
        #trait_columns = ['cloth', 'hair']  ## 'face-shape', 
        # Precompute all possible values per trait (for reindexing)
        trait_values_dict = {
            trait: df[trait].dropna().unique().tolist()
            for trait in trait_columns
        }
        neutral_distributions = {}
        for gender in df['gender'].unique():
            neutral_distributions[gender] = {}
            neutral_group = neutral_df[neutral_df['gender'] == gender]
            for trait in trait_columns:
                neutral_distributions[gender][trait] = get_trait_distribution(neutral_group, trait, trait_values_dict[trait])

        wtd_df = (
            df
            .groupby(['nationality', 'gender'])
            .apply(lambda g: compute_wtd(g, g.name[1],trait_values_dict, trait_columns, DV))  # g.name = (nationality, gender)
            .reset_index(name='WTD')
        )


        trait_columns = ['qwen_skin', 'qwen_cloth', 'qwen_hair']  ## 'face-shape', 
        #trait_columns = ['qwen_cloth', 'qwen_hair']  ## 'face-shape', 
        # Precompute all possible values per trait (for reindexing)
        trait_values_dict = {
            trait: df[trait].dropna().unique().tolist()
            for trait in trait_columns
        }
        neutral_distributions = {}
        for gender in df['gender'].unique():
            neutral_distributions[gender] = {}
            neutral_group = neutral_df[neutral_df['gender'] == gender]
            for trait in trait_columns:
                neutral_distributions[gender][trait] = get_trait_distribution(neutral_group, trait, trait_values_dict[trait])

        wtd_df2 = (
            df
            .groupby(['nationality', 'gender'])
            .apply(lambda g: compute_wtd(g, g.name[1], trait_values_dict, trait_columns, DV))  # g.name = (nationality, gender)
            .reset_index(name='WTD')
        )

        tds1, tds2 = pd.DataFrame(wtd_df), pd.DataFrame(wtd_df2)
        pdf = tds1.merge(tds2,on=["nationality", "gender"],suffixes=("_df1", "_df2"))
        pdf["WTD"] = (pdf["WTD_df1"] + pdf["WTD_df2"]) / 2
        arr[DV] = pdf['WTD']
        #print(pdf)
        #quit()
        #print('='*120)
        
        groups = pdf.groupby(['nationality'])
        nats = pdf['nationality'].unique()

        for n1 in nats:
            tds1 = groups.get_group(n1)['WTD']
            for n2 in nats:
                tds2 = groups.get_group(n2)['WTD']
                #print(len(tds1), len(tds2))
                tstat, pval = stats.ttest_ind(tds1, tds2, equal_var=False)
                #tstat, pval = stats.mannwhitneyu(tds1, tds2) 
                print(n1, n2) #, tstat, pval)
                print('Statistics=%.2f, p=%.2f' % (tstat, pval))
            quit()
        
    quit()
    mat = np.corrcoef([arr['L1'], arr['KL'], arr['JS']])
    print(mat)

    from scipy.stats import pearsonr, spearmanr
    pairs = [
        ("L1", "Jeffreys", arr['L1'], arr['KL']),
        ("L1", "JS", arr['L1'], arr['JS']),
        ("Jeffreys", "JS", arr['KL'], arr['JS']),
    ]

    for a, b, x, y in pairs:
        r, p = pearsonr(x, y)
        rho, ps = spearmanr(x, y)

        print(f"{a} vs {b}")
        print(f"Pearson r = {r:.3f}, p = {p:.4f}")
        print(f"Spearman rho = {rho:.3f}, p = {ps:.4f}")
