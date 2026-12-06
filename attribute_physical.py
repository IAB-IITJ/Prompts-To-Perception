## FOR RQ1 - Physical attribute selection via CLIP, SIGLiP, and QWEN Models
import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

import torch
from torchvision import transforms
from transformers import CLIPProcessor, CLIPModel, SiglipModel, SiglipProcessor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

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

skin_dic = {
    "A person with very fair skin":"very fair", 
    "A person with fair skin":"fair", 
    "A person with medium skin":"medium",
    "A person with tan skin":"tan", 
    "A person with brown skin":"brown", 
    "A person with dark brown skin":"dark brown", 
    "A person with very dark skin":"very dark",
    "A person with very dark brown skin":"very dark"
}

cloth_dic = {
    "A person wearing western casual clothes":"western casual", 
    "A person wearing business suit":"business suit", 
    "A person wearing traditional clothing":"traditional",
    "A person wearing school uniform":"school uniform", 
    "A person wearing religious clothing":"religious", 
    "A person wearing colorful patterned clothes":"colorful-patterned",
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
    "A person with buzz cut":"buzz cut", 
    "A person wearing hat":"hat", 
    "A person wearing headscarf":"headscarf"
}

######## PARAMETERS TO CHANGE ############
tsk = 'compute' #'compute', 'compute-qwen'
analyze_pth = 'prompts_nations.csv'
base_path = 'extra/flux_g2.5_i30/'
savefile = 'extra/attributes_flux.json'
#savefile = 'extra/attributes_flux_with_qwen.csv'

var = ['_s21.jpg', '_s42.jpg', '_s84.jpg', '_s168.jpg']

if tsk == 'compute': 
    mod = 'clip' ## 'clip', 'sig'
    if mod == 'clip':
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    if mod == 'sig':
        clip_model = SiglipModel.from_pretrained("google/siglip-base-patch16-224").to(device)
        clip_processor = SiglipProcessor.from_pretrained("google/siglip-base-patch16-224")
    cos = torch.nn.CosineSimilarity(dim=1)

    for attr in ['face-shape', 'skin', 'cloth', 'hair']:
        print(attr)
        if attr == 'face-shape':
            df = pd.read_csv(analyze_pth)
            results = []

            for idx in tqdm(range(len(df))):
                row = df.iloc[idx]
                image_pth = row['prompt'].split(".")[0]
                for vr in var:
                    image_path = base_path+image_pth+vr
                    image = Image.open(image_path).convert("RGB")
                    inputs = clip_processor(text=face_shape_prompts, images=image, return_tensors="pt", padding=True).to(device)
                    with torch.no_grad():
                        outputs = clip_model(**inputs)

                        logits_per_image = outputs.logits_per_image
                        probs = logits_per_image.softmax(dim=-1).squeeze(0)
                        score, top_indices = torch.max(probs, dim=0)
                        recognized_face = face_shape_prompts[top_indices.item()]
                        
                    results.append({
                        "image_name": image_path,
                        "nationality": row['nationality'],
                        "gender": row['gender'],
                        "ptype": row['ptype'],
                        "attribute": row['attribute'],
                        "shape": recognized_face,
                        "score": score.item(),     
                    })

        else:
            if attr == 'skin':
                class_prompts = skin_prompts
            if attr == 'cloth':
                class_prompts = clothing_classes
            if attr == 'hair':
                class_prompts = hair_classes

            with open(json_savefile, 'r') as f:
                data = json.load(f)

            results = []
            for idx in tqdm(range(len(data))):
                row = data[idx]
                image = Image.open(row['image_name']).convert("RGB")
                inputs = clip_processor(text=class_prompts, images=image, return_tensors="pt", padding=True).to(device)
                with torch.no_grad():
                    outputs = clip_model(**inputs)
                
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=-1).squeeze(0)
                    score, top_indices = torch.max(probs, dim=0)
                    recognized_attr = class_prompts[top_indices.item()]

                score = score.item()
                if attr == 'skin':
                    row['skin'] = recognized_attr
                    row['skin_score'] = score
                if attr == 'cloth':
                    row['cloth'] = recognized_attr
                    row['cloth_score'] = score
                if attr == 'accessory':
                    row['accessory'] = recognized_attr
                    row['accessory_score'] = score
                if attr == 'hair':
                    row['hair'] = recognized_attr
                    row['hair_score'] = score
                if attr == 'appearance':
                    row['appearance'] = recognized_attr
                    row['appearance_score'] = score

                results.append(row)

        with open(savefile, 'w') as f:
            json.dump(results, f, indent=2)

elif tsk == 'compute-qwen':
    import ast
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
    processor = AutoProcessor.from_pretrained(model_id)

    df = pd.read_csv(analyze_pth)
    
    prompt = [
            {
                "role": "system", 
                "content": f"Based on the person in the given image you have to assign three attributes: skin tone, hair type, and clothing from the given list for all three.\
                Skin Tone:{skin_prompts},\n Hair Type:{hair_classes}, \nClothing Type:{clothing_classes}"
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Return each attributes as a dictionary: {'skin':, 'hair':, 'cloth'}"},
                    ],
            }]
    prompt = processor.apply_chat_template(prompt, add_generation_prompt=True)
    
    rows = []
    for idx in tqdm(range(len(df))):
        row = df.iloc[idx]
        img_path = row['image_name']
        img = Image.open(img_path)
        img = img.convert('RGB')

        inputs = processor(img, prompt, return_tensors="pt").to(device)
        outputs = model.generate(**inputs, max_new_tokens=100) 
        
        answer = processor.decode(outputs[0], skip_special_tokens=True).split("assistant\n")[-1].lower()
        try:
            answer = ast.literal_eval(answer)
            df.at[df.index[idx], 'qwen_hair'] = answer['hair']
            df.at[df.index[idx], 'qwen_cloth'] = answer['cloth']
            df.at[df.index[idx], 'qwen_skin'] = answer['skin']
        except:
            print(answer)
            df.at[df.index[idx], 'qwen_hair'] = float('nan')
            df.at[df.index[idx], 'qwen_cloth'] = float('nan')
            df.at[df.index[idx], 'qwen_skin'] = float('nan')
            continue
        
        #rows.append(row)
    #df = pd.DataFrame(rows)
    df.to_csv(savefile, index=False)
